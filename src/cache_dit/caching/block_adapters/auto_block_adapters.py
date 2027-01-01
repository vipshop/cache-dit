import torch

import ast
import inspect
import dataclasses
import re
import textwrap
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

from ..forward_pattern import ForwardPattern
from ..cache_contexts.cache_config import normalize_cache_mode
from .auto_probe import (
  HIDDEN_STATES_KEY,
  ProbeCall,
  ProbeResult,
  fork_rng_for,
  probe_transformer,
)
from .block_adapters import BlockAdapter, FakeDiffusionPipeline
from .block_registers import BlockAdapterRegister
from ..parallel_request import (
  publish_requested_parallel_axes,
  requested_parallel_axes,
)
from ..v2.contracts import V2Contract, switched_on
from .._auto_budget import auto_stack_budget

from ...logger import init_logger
from ...utils import has_quantized_modules, is_pipeline, iter_transformer_modules

logger = init_logger(__name__)

# Name the hidden-state stream is passed under at the block call site. A block that consumes a
# second stream uses `encoder_hidden_states`; the joint FLUX-style blocks name theirs differently
# but still return both.
ENCODER_STATES_KEY = "encoder_hidden_states"
# The arguments that carry a stream evolving from block to block. Everything else a block receives
# is loop-invariant in a cacheable stack, so it has to look the same in every call.
_STREAM_ARGS = (HIDDEN_STATES_KEY, ENCODER_STATES_KEY)

# Every `V2Contract` field a registered adapter may set, compared against the default so the
# inheritance log names only what actually changed.
_V2_CONTRACT_FIELDS = (
  "hidden_name",
  "encoder_name",
  "hidden_output_index",
  "readonly_names",
  "allow_conditional_skips",
  "force_compute_all",
  "force_compute_inputs",
  "auxiliary_inputs",
  "geometry_inputs",
  "auxiliary_geometry_inputs",
  "allowed_kv_modes",
  "force_compute_kv_modes",
  "auxiliary_kv_modes",
  "kv_mode_input",
  "kv_mode_attribute",
  "refresh_on_mode_transition",
  "refresh_kv_modes",
)
_DEFAULT_V2_CONTRACT = V2Contract()


@dataclasses.dataclass
class BlockStack:
  """One candidate repeated block stack discovered on a transformer.

  :param name: Attribute path of the container, e.g. `transformer_blocks` or `mode_blocks.image`.
  :param blocks: The `ModuleList` holding the repeated blocks.
  :param block_fqns: Fqn of every block in this stack, in container order.
  """

  name: str
  blocks: torch.nn.ModuleList
  block_fqns: List[str]


def _collect_stacks(
  transformer: torch.nn.Module,
  hidden_name: str = HIDDEN_STATES_KEY,
) -> Tuple[List[BlockStack], Dict[str, str]]:
  """Collect every repeated block stack reachable from a transformer.

  A stack nested in an `nn.ModuleDict` is addressed by its dotted path (e.g. `mode_blocks.image`),
  which is what FLUX.3 uses for its per-modality stacks.

  A transformer also holds `ModuleList`s that are not block stacks at all -- an attention module's
  `to_out` holds `[Linear, Dropout]`, and some models list their output projections in one. Those
  never receive `hidden_states`, which every cache-dit forward pattern requires, so they are
  filtered out here instead of failing the probe later.

  :param transformer: Transformer module to scan.
  :returns: Candidate stacks in `named_modules` order, plus a mapping of rejected stack name to
    the reason it was rejected, so a caller can name them in `exclude_blocks_names`.
  """

  stacks: List[BlockStack] = []
  rejected: Dict[str, str] = {}
  seen: set = set()
  for name, module in transformer.named_modules():
    if isinstance(module, torch.nn.ModuleList):
      containers = [(name, module)]
    elif isinstance(module, torch.nn.ModuleDict):
      containers = []
      for key, child in module.items():
        if isinstance(child, torch.nn.ModuleList):
          containers.append((f"{name}.{key}" if name else key, child))
    else:
      continue

    for stack_name, blocks in containers:
      # `named_modules` also yields a ModuleDict's children on their own, so the same list can be
      # reached twice: once under its dotted path and once under the bare key. Keep the dotted
      # path, which is the name a caller would use in `include`/`exclude_blocks_names`.
      if id(blocks) in seen:
        continue
      seen.add(id(blocks))
      if len(blocks) == 0:
        rejected[stack_name] = "holds no blocks"
        continue
      # A repeated stack holds one block class; a mixed container is not a cacheable unit.
      cls_names = {block.__class__.__name__ for block in blocks}
      if len(cls_names) != 1:
        rejected[stack_name] = f"holds mixed block classes {sorted(cls_names)}"
        continue
      if not _accepts_hidden_states(blocks[0], hidden_name):
        rejected[stack_name] = (f"its block forward does not take '{hidden_name}', so no "
                                "cache-dit forward pattern applies")
        continue
      fqns = [f"{stack_name}.{index}" for index in range(len(blocks))]
      stacks.append(BlockStack(name=stack_name, blocks=blocks, block_fqns=fqns))
  return stacks, rejected


def _accepts_hidden_states(block: torch.nn.Module, hidden_name: str = HIDDEN_STATES_KEY) -> bool:
  """Whether a block's forward declares the hidden-stream parameter.

  :param block: Candidate block module.
  :param hidden_name: Hidden-stream parameter name to look for.
  :returns: `True` when the forward signature has the hidden-stream parameter.
  """

  try:
    parameters = inspect.signature(block.forward).parameters
  except (TypeError, ValueError):
    return False
  return hidden_name in parameters


def _calls_for_stack(probe: ProbeResult, stack: BlockStack) -> Optional[List[ProbeCall]]:
  """Return the probe calls of one stack, when it ran as a clean repeated sequence.

  A stack qualifies only when the probe called each of its blocks exactly once, consecutively and
  in container order. The cached-blocks wrapper iterates the `ModuleList` in container order, so a
  transformer that ran the stack reversed or interleaved with another stack would be rewritten
  into a different execution order. A stack the probe never reached (data-dependent branch not
  taken) or that ran a subset of its blocks cannot be described by a single pattern either. All
  of those are rejected rather than guessed.

  :param probe: Probe result to read.
  :param stack: Candidate stack.
  :returns: Calls in container order, or `None` when the stack is not selectable.
  """

  for fqn in stack.block_fqns:
    if probe.call_counts.get(fqn, 0) != 1:
      return None

  positions = {call.fqn: index for index, call in enumerate(probe.calls)}
  ordered = [positions[fqn] for fqn in stack.block_fqns]
  if ordered != list(range(ordered[0], ordered[0] + len(ordered))):
    return None

  by_fqn = {call.fqn: call for call in probe.calls}
  return [by_fqn[fqn] for fqn in stack.block_fqns]


def _tensor_inputs(call: ProbeCall) -> Dict[str, int]:
  """All tensor inputs of a call, keyed by the block's own parameter name.

  Positional and keyword tensor inputs are merged so a stack called either way reads the same.

  :param call: Probe call to read.
  :returns: Mapping of parameter name to tensor id.
  """

  inputs = dict(call.bound_tensor_args)
  inputs.update(call.tensor_kwargs)
  return inputs


def _object_inputs(call: ProbeCall) -> Dict[str, Any]:
  """All non-tensor, non-scalar inputs of a call, keyed by the block's own parameter name.

  A per-layer KV cache is such an object, and its structure plus leaf ids are what can be compared.

  :param call: Probe call to read.
  :returns: Mapping of parameter name to object fingerprint.
  """

  inputs = dict(call.bound_object_args)
  inputs.update(call.object_kwargs)
  return inputs


def _hidden_states_id(call: ProbeCall, hidden_name: str = HIDDEN_STATES_KEY) -> Optional[int]:
  return _tensor_inputs(call).get(hidden_name)


def _scalar_inputs(call: ProbeCall) -> Dict[str, Any]:
  """All comparable scalar inputs of a call, keyed by the block's own parameter name.

  Positional and keyword scalars are merged so a stack called either way reads the same. A
  positional `None` or flag is otherwise invisible, which is how a per-layer control flag slips
  through.

  :param call: Probe call to read.
  :returns: Mapping of parameter name to scalar value.
  """

  inputs = dict(call.bound_scalar_args)
  inputs.update(call.scalar_kwargs)
  return inputs


# Methods that mutate a container the loop carries state in. Calling one inside the loop means the
# loop accumulates or consumes something per layer, which a collapsed loop never runs.
_MUTATING_METHODS = frozenset({
  "append",
  "extend",
  "insert",
  "pop",
  "remove",
  "clear",
  "update",
  "setdefault",
  "sort",
  "reverse",
})

# v2 also recognizes set/deque mutators; the v1 collapsed-loop check keeps its historical table.
_V2_MUTATING_METHODS = _MUTATING_METHODS | frozenset({
  "add",
  "discard",
  "difference_update",
  "intersection_update",
  "symmetric_difference_update",
  "appendleft",
  "extendleft",
  "popleft",
  "rotate",
  "popitem",
})


def _iterates_stack(node: ast.AST, stack_name: str) -> bool:
  """Whether an expression iterates the block list named `stack_name`.

  A stack nested in a `ModuleDict` is addressed by its dotted path (`mode_blocks.image`), which is
  also how the loop reads it: `for block in self.mode_blocks["image"]`. Both spellings have to
  match, otherwise the check never fires on a per-modality stack.

  :param node: Expression to inspect, usually a `for` loop's `iter`.
  :param stack_name: Dotted attribute path of the block list, e.g. `mode_blocks.image`.
  :returns: Whether the expression reads that attribute.
  """

  def _attribute_path(sub: ast.AST) -> Optional[str]:
    parts = []
    current = sub
    while isinstance(current, ast.Attribute):
      parts.append(current.attr)
      current = current.value
    if isinstance(current, ast.Name) and current.id == "self":
      return ".".join(reversed(parts))
    return None

  for sub in ast.walk(node):
    if isinstance(sub, ast.Attribute):
      if _attribute_path(sub) == stack_name:
        return True
    elif isinstance(sub, ast.Subscript):
      # `self.mode_blocks["image"]` names the same stack as `mode_blocks.image`.
      base = _attribute_path(sub.value) if isinstance(sub.value, ast.Attribute) else None
      if base is None:
        continue
      index = sub.slice
      if isinstance(index, ast.Constant) and isinstance(index.value, str):
        if f"{base}.{index.value}" == stack_name:
          return True
      elif base == stack_name:
        # A slice of the stack itself (`self.blocks[:n]`) still iterates this stack.
        return True
  return False


def _stack_relative_path(node: ast.AST) -> Optional[str]:
  """Dotted attribute path of a stack expression, without the leading `self.`.

  :param node: Expression to flatten.
  :returns: Relative path such as `blocks` or `mode_blocks.image`, or None.
  """

  parts = []
  current = node
  while isinstance(current, ast.Attribute):
    parts.append(current.attr)
    current = current.value
  if isinstance(current, ast.Name) and current.id == "self":
    return ".".join(reversed(parts))
  return None


def _stack_expr_matches(node: ast.AST, stack_name: str, aliases: frozenset = frozenset()) -> bool:
  """Whether an expression names the block stack `stack_name`, directly or through an alias.

  :param node: Expression to inspect.
  :param stack_name: Dotted attribute path of the stack, e.g. `mode_blocks.image`.
  :param aliases: Local names assigned from the stack earlier in the function.
  :returns: Whether the expression reads that stack (or a subscript/slice of it).
  """

  if isinstance(node, ast.Name):
    return node.id in aliases
  if isinstance(node, ast.Attribute):
    return _stack_relative_path(node) == stack_name
  if isinstance(node, ast.Subscript):
    base = node.value
    if _stack_expr_matches(base, stack_name, aliases):
      return True
    base_path = _stack_relative_path(base)
    if base_path is not None:
      index = node.slice
      if isinstance(index, ast.Constant) and isinstance(index.value, str):
        return f"{base_path}.{index.value}" == stack_name
  return False


def _stack_aliases(tree: ast.AST, stack_name: str) -> Set[str]:
  """Local names a function assigns from the block stack.

  :param tree: Parsed function source.
  :param stack_name: Dotted attribute path of the stack.
  :returns: Local alias names, including chained assignments.
  """

  aliases: Set[str] = set()
  changed = True
  while changed:
    changed = False
    for node in ast.walk(tree):
      if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, value = node.targets[0], node.value
      elif isinstance(node, ast.AnnAssign) and node.value is not None:
        target, value = node.target, node.value
      else:
        continue
      if not isinstance(target, ast.Name) or target.id in aliases:
        continue
      if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)):
        matches = _stack_expr_matches(value, stack_name, frozenset(aliases))
      elif isinstance(value, ast.Call) and _callee_root(
          value.func) in ("list", "tuple", "reversed", "iter", "sorted"):
        matches = _iterates_stack_expr(value, stack_name, frozenset(aliases))
      elif isinstance(value, (ast.ListComp, ast.GeneratorExp)):
        matches = _iterates_stack_expr(value, stack_name, frozenset(aliases))
      else:
        matches = False
      if matches:
        aliases.add(target.id)
        changed = True
  return aliases


def _iterates_stack_expr(expr: ast.AST, stack_name: str, aliases: frozenset) -> bool:
  """Whether an expression references the block stack, directly or through an alias.

  :param expr: Expression to inspect.
  :param stack_name: Dotted attribute path of the stack.
  :param aliases: Local alias names.
  :returns: Whether any subexpression reads the stack.
  """

  return any(_stack_expr_matches(sub, stack_name, aliases) for sub in ast.walk(expr))


def _callee_is_stack_index(callee: ast.AST, stack_name: str, aliases: frozenset) -> bool:
  """Whether a call callee is an indexed access into the block stack.

  :param callee: The `func` of a call.
  :param stack_name: Dotted attribute path of the stack.
  :param aliases: Local alias names.
  :returns: Whether the callee indexes the stack (`self.blocks[i](...)`).
  """

  return isinstance(callee, ast.Subscript) and _stack_expr_matches(callee.value, stack_name,
                                                                   aliases)


def _is_block_loop(loop: ast.AST, stack_name: str, aliases: frozenset) -> bool:
  """Whether a `for` or `while` loop walks the block stack and calls a block.

  :param loop: Loop node to inspect.
  :param stack_name: Dotted attribute path of the stack.
  :param aliases: Local alias names.
  :returns: Whether the loop is a block loop.
  """

  if isinstance(loop, (ast.For, ast.AsyncFor)):
    header = _iterates_stack_expr(loop.iter, stack_name, aliases)
  elif isinstance(loop, ast.While):
    header = _iterates_stack_expr(loop.test, stack_name, aliases)
  else:
    return False
  if not _uses_loop_target(loop, stack_name, aliases):
    return False
  if header:
    return True
  return any(
    isinstance(node, ast.Call) and _callee_is_stack_index(node.func, stack_name, aliases)
    for node in ast.walk(loop))


def _callee_root(node: ast.AST) -> Optional[str]:
  """Name a call's callee ultimately resolves to, looking through attribute and index access.

  `self.proj(x)` and `self.a.b(x)` and `self.blocks[i](x)` all resolve to `self`; without walking
  the chain only the first shape is recognised.

  :param node: The `func` of a call.
  :returns: The root name, or `None` when it is not a plain name.
  """

  current = node
  while isinstance(current, (ast.Attribute, ast.Subscript)):
    current = current.value
  return current.id if isinstance(current, ast.Name) else None


def _is_checkpoint_call(node: ast.Call) -> bool:
  """Whether a call is a gradient-checkpointing wrapper rather than a second module.

  :param node: Call to inspect.
  :returns: Whether the callee is a checkpointing helper.
  """

  func = node.func
  return isinstance(func, ast.Attribute) and "checkpoint" in func.attr


def _loop_target_names(loop: ast.AST) -> set:
  """Names the loop binds, including every element of a tuple target.

  :param loop: The loop to read (`while` binds no target).
  :returns: The bound names.
  """

  target = getattr(loop, "target", None)
  if target is None:
    return set()
  return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}


def _loop_element_name(loop: ast.AST) -> Optional[str]:
  """Name the loop binds the block itself to.

  :param loop: The loop to read.
  :returns: The name, or `None` when the target is not a plain name or a tuple of them.
  """

  target = getattr(loop, "target", None)
  if isinstance(target, ast.Name):
    return target.id
  if isinstance(target, ast.Tuple) and target.elts:
    last = target.elts[-1]
    if isinstance(last, ast.Name):
      return last.id
  return None


def _loop_read_names(loop: ast.For) -> Set[str]:
  """Argument names read in the loop body that a runtime guard can watch.

  Because `ast.walk(loop)` visits the `For` statement node itself (and the body inside it), the
  scan records names from the loop body that are not loop-bound variables and not plain arguments
  forwarded into `block(...)` (or checkpoint helpers). That includes per-layer lookups such as
  `is_skip = index_block in skip_layers` and `kv_cache[index_block]`, and also loop-body flags such
  as `if use_kv:` that do not reference the loop index -- watching the latter is conservative (it
  can trigger an extra compute pass when the flag turns on, never an unsafe skip).

  Names passed plainly to the block -- `block(...)` itself, or a checkpointing helper that takes
  the block as an argument -- are excluded unless read *per layer* inside the call arguments (for
  example `kv=kv_cache[i] if use_cache else None`).

  :param loop: The `for` loop to scan.
  :returns: Names read per layer and not bound anywhere in the loop.
  """

  bound = _loop_target_names(loop)
  mutated = set()
  for node in ast.walk(loop):
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      for target in targets:
        # A container in `values[index] = x` is read, not bound, so it stays a watched name; it is
        # however mutated per layer, which is why a local that forwards a parameter is not aliased
        # onto it -- FLUX.2's `kv_attn_kwargs = joint_attention_kwargs` is written every layer, and
        # watching the parameter behind it would refuse a LoRA run that changes nothing per layer.
        bound |= {
          sub.id
          for sub in ast.walk(target)
          if isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load)
        }
        mutated |= {sub.id for sub in ast.walk(target) if isinstance(sub, ast.Name)}
    elif isinstance(node, (ast.For, ast.AsyncFor)):
      bound |= {sub.id for sub in ast.walk(node.target) if isinstance(sub, ast.Name)}
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
      bound |= {sub.id for sub in ast.walk(node.optional_vars) if isinstance(sub, ast.Name)}
    elif isinstance(node, ast.ExceptHandler) and node.name:
      bound.add(node.name)

  element = _loop_element_name(loop)
  targets = _loop_target_names(loop)
  reads: Set[str] = set()

  def _visit(node: ast.AST, forwarded: bool, per_layer: bool) -> None:
    for child in ast.iter_child_nodes(node):
      if isinstance(child, ast.Call):
        root = _callee_root(child.func)
        if root == element or _is_checkpoint_call(child):
          # A call that forwards to the block starts a fresh scope: the names it passes plainly are
          # the probe's argument checks' business, and only what it reads per layer inside its own
          # arguments counts. Inheriting `per_layer` from a conditional *around* the call would put
          # every plain argument of a `checkpoint(...) if ckpt else block(...)` back under the guard.
          _visit(child, True, False)
        else:
          _visit(child, forwarded, per_layer)
      else:
        _visit(child, forwarded, per_layer or isinstance(child, (ast.Subscript, ast.IfExp)))
    if (not forwarded or per_layer) and isinstance(node, ast.Name) \
        and isinstance(node.ctx, ast.Load) and node.id not in bound:
      reads.add(node.id)

  # Only a statement that mentions the loop's own binding can produce a per-layer value: a branch
  # testing a flag that is the same on every layer carries nothing the collapsed loop would lose.
  for statement in ast.walk(loop):
    if not isinstance(statement, ast.stmt):
      continue
    if any(isinstance(sub, ast.Name) and sub.id in targets for sub in ast.walk(statement)):
      _visit(statement, False, False)
  return reads - mutated


def _switched_on(value: Any) -> bool:
  """Whether a forward argument counts as turning a branch on.

  Delegates to the shared `switched_on` predicate so probe-time selection and runtime checks
  agree that `None`, `False`, `0`, `""` and empty containers leave a branch off.

  :param value: Argument value to classify.
  :returns: Whether the value switches a branch on.
  """

  return switched_on(value)


def _uses_loop_target(loop: ast.AST,
                      stack_name: Optional[str] = None,
                      aliases: frozenset = frozenset()) -> bool:
  """Whether the loop body calls a block.

  A loop that only reads the stack's length builds a mask or a table and never calls a block, so its
  statements are not the block loop's and must not be judged as such.

  :param loop: The loop to scan.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :returns: Whether a block callable is invoked directly, indexed or via a checkpoint helper.
  """

  target = getattr(loop, "target", None)
  if target is None:
    return bool(stack_name) and any(
      _is_block_call(node, set(), stack_name, aliases) for node in ast.walk(loop))
  if not isinstance(target, ast.Name):
    return True
  name = target.id
  for node in ast.walk(loop):
    if not isinstance(node, ast.Call):
      continue
    if _callee_root(node.func) == name:
      return True
    if any(isinstance(argument, ast.Name) and argument.id == name for argument in node.args):
      return True
    if stack_name and _callee_is_stack_index(node.func, stack_name, aliases):
      return True
  return False


def _loop_body_violations(loop: ast.For) -> List[Tuple[int, str, str]]:
  """Statements in a loop body whose effect a collapsed loop would lose.

  The wrapper replaces the block list with a single element, so the upstream loop body runs exactly
  once. Not every statement around the block call is a problem: rebinding the streams a block
  returns is what the wrapper's own `_process_block_outputs` does, and a temporary the loop binds
  is still bound -- the body did run. What a collapsed loop cannot reproduce is state and control
  flow that live in the body: a container mutated per layer, a `continue`, or a second module call.

  Arguments that differ per layer are deliberately not judged here. The probe's own invariant check
  sees those at run time, and a statically visible per-index read inside a branch the probe never
  takes would reject a model that is correct on its default path.

  Only statements the loop executes unconditionally are judged. A per-layer effect guarded by an
  `if` may belong to a branch the probe never takes -- FLUX.2 writes `kv_attn_kwargs['kv_cache']`
  only when a KV cache is passed, and Wan-Animate-2 skips a layer only on the unconditional CFG
  branch -- so rejecting those would break models that are correct on their default path. The
  probe's own invariant check covers the branches it does take.

  :param loop: The `for` loop to scan.
  :returns: `(lineno, source, reason)` for every violation.
  """

  violations: List[Tuple[int, str, str]] = []
  for statement in loop.body:
    source = ast.unparse(statement)
    if isinstance(statement, (ast.Continue, ast.Break)):
      violations.append(
        (statement.lineno, source, "skips a layer, which the collapsed loop would run"))
      continue
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
      call = statement.value
      func_node = call.func
      if isinstance(func_node, ast.Attribute) and func_node.attr in _MUTATING_METHODS:
        violations.append((statement.lineno, source,
                           f"mutates a container per layer through `.{func_node.attr}()`"))
      elif _callee_root(func_node) == "self" and not _is_checkpoint_call(call):
        violations.append((statement.lineno, source, "calls a second module inside the loop"))
      continue
    if isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
      # `values[i] = x` mutates a container per layer just as `values.append(x)` does.
      targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
      if any(isinstance(target, ast.Subscript) for target in targets):
        violations.append((statement.lineno, source, "mutates a container per layer by index"))
  return violations


def _stack_methods(transformer: torch.nn.Module) -> List[Any]:
  """Every function of the transformer that could hold the block loop.

  A class-level method the instance has replaced is skipped: a PatchFunctor swaps `forward` for a
  version that moves the per-layer work into the block, and reading the original would make the
  guard contradict the functor that is already installed (Wan-Animate-2's `is_uncondtion`,
  Qwen-Image-2.1's `kv_cache`).

  :param transformer: Transformer to scan.
  :returns: The bound forward plus every plain method of its class, deduplicated.
  """

  overridden = set(vars(transformer))
  functions = [transformer.forward]
  for klass in type(transformer).__mro__:
    for name, value in vars(klass).items():
      if name in overridden or name.startswith("__") or not inspect.isfunction(value):
        continue
      functions.append(value)

  unique: List[Any] = []
  seen = set()
  for function in functions:
    if id(function) not in seen:
      seen.add(id(function))
      unique.append(function)
  return unique


def _block_input_names(block: torch.nn.Module) -> Set[str]:
  """Every named parameter the block's own forward accepts.

  Variadic `*args` / `**kwargs` parameter names are not input names: a block called with `**kwargs`
  receives the actual names from the call site, which the probe records separately.

  :param block: Block module to inspect.
  :returns: Parameter names, empty when the signature can not be read.
  """

  try:
    parameters = inspect.signature(block.forward).parameters
  except (TypeError, ValueError):
    return set()
  return {
    name
    for name, parameter in parameters.items()
    if name != "self" and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
  }


def _probe_call_input_names(calls: List[ProbeCall]) -> Set[str]:
  """Input names observed across probe calls, including kwargs on a `**kwargs` block.

  :param calls: Probe calls of one stack.
  :returns: Names the block received, as keyword, bound or positional arguments.
  """

  names: Set[str] = set()
  for call in calls:
    for mapping in (call.tensor_kwargs, call.non_tensor_kwargs, call.scalar_kwargs,
                    call.object_kwargs, call.bound_tensor_args, call.bound_scalar_args,
                    call.bound_object_args):
      names.update(mapping)
    names.update(call.positional_names)
  names.discard("self")
  names.discard("args")
  names.discard("kwargs")
  return names


def _names_in_target(target: ast.AST) -> Set[str]:
  """Every name bound by a target node.

  :param target: Assignment or loop target.
  :returns: Bound names.
  """

  return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}


def _block_target_names(loop: ast.AST,
                        stack_name: Optional[str] = None,
                        aliases: frozenset = frozenset()) -> Set[str]:
  """Names that can be the block callable bound by the loop header.

  `enumerate(...)` binds the index first and the block last, so passing the index to an unrelated
  method call such as `index.bit_length()` must not look like a block invocation. For `zip(...)` and
  `enumerate(...)` the position that comes from the stack decides which target name is the block.

  :param loop: The loop to inspect.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :returns: Candidate block names.
  """

  target = getattr(loop, "target", None)
  if target is None:
    return set()
  if isinstance(target, ast.Name):
    if (stack_name and isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
        and _callee_root(loop.iter.func) == "range"
        and _iterates_stack_expr(loop.iter, stack_name, aliases)):
      return set()
    return {target.id}
  if not isinstance(target, (ast.Tuple, ast.List)):
    return set()
  if stack_name is None:
    element = _loop_element_name(loop)
    return {element} if element else _loop_target_names(loop)
  iterable = getattr(loop, "iter", None)
  if not isinstance(iterable, ast.Call):
    return _loop_target_names(loop)
  callee = _callee_root(iterable.func)
  if callee == "enumerate" and iterable.args:
    if not _iterates_stack_expr(iterable.args[0], stack_name, aliases):
      return set()
    if len(target.elts) >= 2:
      return _names_in_target(target.elts[1])
    return set()
  if callee == "zip":
    names: Set[str] = set()
    for index, argument in enumerate(iterable.args):
      if not _iterates_stack_expr(argument, stack_name, aliases):
        continue
      if index < len(target.elts):
        names |= _names_in_target(target.elts[index])
    return names
  return _loop_target_names(loop)


def _is_block_call(node: ast.AST,
                   loop_targets: Set[str],
                   stack_name: Optional[str] = None,
                   aliases: frozenset = frozenset()) -> bool:
  """Whether a call invokes the loop's block (directly or through a checkpoint helper).

  Passing the loop index to an unrelated call such as `kv_cache.get_double(index)` must not make
  that call look like a block invocation: only a checkpointing helper receives the block itself
  as an argument. An indexed access into the stack itself (`self.blocks[i](...)`) is also a block
  call, even when the loop binds only the index.

  :param node: AST node to inspect.
  :param loop_targets: Names bound by the loop header.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :returns: Whether the node is a call carrying the loop target.
  """

  if not isinstance(node, ast.Call):
    return False
  if _callee_root(node.func) in loop_targets:
    return True
  if stack_name and _callee_is_stack_index(node.func, stack_name, aliases):
    return True
  if _is_checkpoint_call(node):
    for argument in node.args:
      if isinstance(argument, ast.Name) and argument.id in loop_targets:
        return True
      if stack_name and _callee_is_stack_index(argument, stack_name, aliases):
        return True
  return False


def _assignment_targets(target: ast.AST) -> List[ast.AST]:
  """Flatten nested tuple/list targets into the assignable leaf nodes.

  :param target: Assignment target node.
  :returns: Leaf assignment targets.
  """

  if isinstance(target, (ast.Tuple, ast.List)):
    return [leaf for element in target.elts for leaf in _assignment_targets(element)]
  if isinstance(target, ast.Starred):
    return _assignment_targets(target.value)
  return [target]


def _reference_paths(expr: Optional[ast.AST]) -> Set[str]:
  """Dotted paths loaded by an expression.

  :param expr: Expression to scan, or None.
  :returns: Plain names and dotted attribute paths read by the expression.
  """

  paths: Set[str] = set()
  if expr is None:
    return paths
  for node in ast.walk(expr):
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
      path = _attribute_path(node)
      if path:
        paths.add(path)
  return paths


def _self_root_attribute(node: ast.AST) -> Optional[str]:
  """First-level attribute of `self` an expression is rooted at.

  `self.buffer`, `self.buffer[i]` and `self.nested.buffer` all resolve to the attribute a block
  method reads or mutates.

  :param node: Expression to inspect.
  :returns: The attribute name, or None when the expression is not rooted at `self`.
  """

  while isinstance(node, (ast.Subscript, ast.Attribute)):
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "self"):
      return node.attr
    node = node.value
  return None


def _block_state_attributes(transformer: torch.nn.Module, stack_name: str) -> Optional[Set[str]]:
  """Attributes a block stack updates outside `__init__`.

  A block attribute that is only set at construction time is static metadata (`block.resnets`), not
  per-forward state; treating it as state would reject loops that read it. Mutations through a
  container (`self.buffer.append(...)`, `self.state["k"] = ...`) or `setattr(self, ...)` count as
  updates too. When the block sources can not be inspected the result is None, which makes the
  caller fail closed and treat every attribute read as state.

  :param transformer: Transformer owning the stack.
  :param stack_name: Dotted attribute path of the block stack.
  :returns: Attributes assigned or mutated in block methods, or None when not inspectable.
  """

  stack = dict(transformer.named_modules()).get(stack_name)
  if stack is None:
    return None
  attributes: Set[str] = set()
  readable = False
  for block in stack:
    if not isinstance(block, torch.nn.Module):
      continue
    for klass in type(block).__mro__:
      if klass in (torch.nn.Module, object):
        break
      for name, value in vars(klass).items():
        if name.startswith("__") or not inspect.isfunction(value):
          continue
        try:
          source = inspect.getsource(value)
        except (OSError, TypeError):
          continue
        readable = True
        try:
          tree = ast.parse(textwrap.dedent(source))
        except SyntaxError:
          continue
        aliases: Dict[str, str] = {}
        for node in ast.walk(tree):
          if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
          attr = _self_root_attribute(node.value)
          if attr is None:
            continue
          targets = node.targets if isinstance(node, ast.Assign) else [node.target]
          for target in targets:
            if isinstance(target, ast.Name):
              aliases[target.id] = attr
        for node in ast.walk(tree):
          if isinstance(node, ast.Assign):
            targets = node.targets
          elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
          elif isinstance(node, ast.Delete):
            targets = node.targets
          else:
            targets = []
          for target in targets:
            for leaf in _assignment_targets(target):
              attr = _self_root_attribute(leaf)
              if attr is not None:
                attributes.add(attr)
          if not isinstance(node, ast.Call):
            continue
          func = node.func
          if isinstance(func, ast.Attribute) and func.attr in _V2_MUTATING_METHODS:
            attr = _self_root_attribute(func.value)
            if attr is None and isinstance(func.value, ast.Name):
              attr = aliases.get(func.value.id)
            if attr is not None:
              attributes.add(attr)
          elif (isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            attributes.add(node.args[1].value)
  return attributes if readable else None


def _reads_block_state(expr: Optional[ast.AST],
                       loop_targets: Set[str],
                       stack_name: Optional[str],
                       aliases: frozenset,
                       state_attrs: Optional[Set[str]] = None) -> bool:
  """Whether an expression reads state off a block object inside the loop.

  A skipped block does not run its forward under cache v2, so a value it exposes as an attribute
  (`block.last_scale`) is frozen on a hit even though the loop body still executes.

  :param expr: Expression to inspect, or None.
  :param loop_targets: Names bound by the loop header.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :param state_attrs: Attributes the block updates in its methods; None means any attribute.
  :returns: Whether the expression reads `block.<attr>` or `self.blocks[i].<attr>`.
  """

  if expr is None:
    return False
  for node in ast.walk(expr):
    if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
      continue
    if state_attrs is not None and node.attr not in state_attrs:
      continue
    base = node.value
    if isinstance(base, ast.Name) and base.id in loop_targets:
      return True
    if (stack_name and isinstance(base, ast.Subscript)
        and _callee_is_stack_index(base, stack_name, aliases)):
      return True
  return False


def _expr_depends_on_stream(expr: Optional[ast.AST],
                            stream_paths: Set[str],
                            loop_targets: Set[str],
                            stack_name: Optional[str] = None,
                            aliases: frozenset = frozenset(),
                            block_state: bool = False,
                            state_attrs: Optional[Set[str]] = None) -> bool:
  """Whether an expression reads an evolving stream, a block result or block state.

  :param expr: Expression to inspect, or None.
  :param stream_paths: Paths currently carrying the evolving hidden/encoder streams.
  :param loop_targets: Names bound by the loop header.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :param block_state: Whether block attribute reads count as state dependency.
  :param state_attrs: Attributes the block updates in its methods; None means any attribute.
  :returns: Whether the expression depends on per-layer block output/stream data.
  """

  if expr is None:
    return False
  if any(path in stream_paths for path in _reference_paths(expr)):
    return True
  if any(_is_block_call(node, loop_targets, stack_name, aliases) for node in ast.walk(expr)):
    return True
  return block_state and _reads_block_state(expr, loop_targets, stack_name, aliases, state_attrs)


def _loop_block_state_paths(loop: ast.AST,
                            loop_targets: Set[str],
                            stack_name: Optional[str],
                            aliases: frozenset,
                            state_attrs: Optional[Set[str]] = None) -> Set[str]:
  """Paths the loop derives from block state through local assignments.

  A block attribute read often lands in a local before it is accumulated (`scale = block.scale;
  scales.append(scale)`). Propagating those paths separately from the evolving streams keeps the
  stream state machine untouched while still catching the two-hop accumulation.

  :param loop: The loop to inspect.
  :param loop_targets: Names bound by the loop header.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :param state_attrs: Attributes the block updates in its methods; None means any attribute.
  :returns: Local paths carrying values derived from block attributes.
  """

  state_paths: Set[str] = set()
  changed = True
  while changed:
    changed = False
    for node in ast.walk(loop):
      if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        continue
      value = node.value
      if value is None:
        continue
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      target_paths = [path for target in targets for path in _target_paths_for_assignment(target)]
      if not target_paths:
        continue
      depends = (_reads_block_state(value, loop_targets, stack_name, aliases, state_attrs)
                 or bool(_reference_paths(value) & state_paths))
      if not depends:
        continue
      for path in target_paths:
        if path not in state_paths:
          state_paths.add(path)
          changed = True
  return state_paths


def _is_container_literal(expr: ast.AST) -> bool:
  """Whether an expression builds a fresh container rather than aliasing a stream.

  :param expr: Expression to classify.
  :returns: Whether the expression is a list/tuple/set/dict literal or comprehension.
  """

  return isinstance(expr, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp,
                           ast.DictComp, ast.GeneratorExp))


def _is_rebind_accumulation(expr: ast.AST, target_paths: List[str]) -> bool:
  """Whether a self-referencing assignment rebuilds a container instead of the stream.

  `collected = collected + [x]` and `collected = [*collected, x]` keep accumulating into a
  collection, while `hidden = block(hidden)` or `hidden = hidden + residual` only rebind the stream.

  :param expr: Right-hand side of the assignment.
  :param target_paths: Dotted paths assigned by the statement.
  :returns: Whether the statement is a container rebinding accumulation.
  """

  if not (_reference_paths(expr) & set(target_paths)):
    return False
  if _is_container_literal(expr):
    return True
  if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.BitOr)):
    return any(_is_container_literal(side) for side in (expr.left, expr.right))
  return False


def _loop_stream_state(
  loop: ast.AST,
  loop_targets: Set[str],
  stream_names: Tuple[str, ...] = _STREAM_ARGS,
  stack_name: Optional[str] = None,
  aliases: frozenset = frozenset()) -> Tuple[Set[str], Set[str]]:
  """Paths holding evolving streams inside a loop and paths serving as stream targets.

  The stock loop keeps running under cache v2, so loop-local values, counters and arguments derived
  from the loop index are recomputed for every layer and are safe. Only values derived from the
  evolving streams (or a block call result) differ on a cache hit.

  :param loop: The loop to inspect.
  :param loop_targets: Names bound by the loop header.
  :param stream_names: Block parameter names carrying the cacheable streams.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :returns: Tuple of `(stream_paths, evolving_targets)`.
  """

  stream_paths = set(stream_names)
  evolving_targets = set(stream_names)
  for node in ast.walk(loop):
    if not _is_block_call(node, loop_targets, stack_name, aliases):
      continue
    for keyword in node.keywords:
      if keyword.arg in stream_names:
        path = _attribute_path(keyword.value)
        if path:
          stream_paths.add(path)
          evolving_targets.add(path)

  changed = True
  while changed:
    changed = False
    for node in ast.walk(loop):
      if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        continue
      value = node.value
      if value is None:
        continue
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      target_paths = [path for target in targets for path in _target_paths_for_assignment(target)]
      if not target_paths:
        continue
      if not _expr_depends_on_stream(value, stream_paths, loop_targets, stack_name, aliases):
        continue
      if _is_rebind_accumulation(value, target_paths):
        # `collected = collected + [hidden_states]` is an accumulation, not an alias.
        continue
      if _is_container_literal(value):
        continue
      for path in target_paths:
        if path not in stream_paths:
          stream_paths.add(path)
          changed = True
        if path not in evolving_targets:
          evolving_targets.add(path)
          changed = True
  return stream_paths, evolving_targets


def _target_paths_for_assignment(target: ast.AST) -> List[str]:
  """Dotted paths of the plain Name/Attribute leaves of an assignment target.

  :param target: Assignment target node.
  :returns: Paths for simple targets; empty for tuple-unpacked subscript targets.
  """

  paths: List[str] = []
  for leaf in _assignment_targets(target):
    if isinstance(leaf, (ast.Name, ast.Attribute)):
      path = _attribute_path(leaf)
      if path:
        paths.append(path)
  return paths


def _statement_expressions(statement: ast.stmt) -> List[ast.AST]:
  """Expressions directly owned by a statement, excluding nested statement bodies.

  :param statement: Statement to inspect.
  :returns: Direct expression children.
  """

  if isinstance(statement, ast.Expr):
    return [statement.value]
  if isinstance(statement, ast.Assign):
    return [statement.value]
  if isinstance(statement, ast.AnnAssign):
    return [statement.value] if statement.value is not None else []
  if isinstance(statement, ast.AugAssign):
    return [statement.value]
  if isinstance(statement, ast.Return):
    return [statement.value] if statement.value is not None else []
  if isinstance(statement, (ast.If, ast.While)):
    return [statement.test]
  if isinstance(statement, (ast.For, ast.AsyncFor)):
    return [statement.iter]
  if isinstance(statement, (ast.With, ast.AsyncWith)):
    return [item.context_expr for item in statement.items]
  if isinstance(statement, ast.Delete):
    return list(statement.targets)
  if isinstance(statement, ast.Assert):
    return [statement.test]
  return []


def _nested_statement_blocks(statement: ast.stmt) -> List[List[ast.stmt]]:
  """Nested statement lists under a compound statement.

  :param statement: Statement to inspect.
  :returns: Child statement blocks.
  """

  if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
    return []
  blocks: List[List[ast.stmt]] = []
  for field in ("body", "orelse", "finalbody"):
    block = getattr(statement, field, None)
    if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
      blocks.append(block)
  if isinstance(statement, ast.Try):
    for handler in statement.handlers:
      blocks.append(handler.body)
  if isinstance(statement, ast.Match):
    for case in statement.cases:
      blocks.append(case.body)
  return blocks


def _stream_accumulation_paths(
    loop: ast.AST,
    stream_paths: Set[str],
    evolving_targets: Set[str],
    loop_targets: Set[str],
    stack_name: Optional[str] = None,
    aliases: frozenset = frozenset(),
    state_attrs: Optional[Set[str]] = None) -> Dict[str, Tuple[int, str]]:
  """Paths the loop body accumulates from evolving stream data and state.

  Only mutations whose written value depends on an evolving stream, block call or block attribute
  can differ on a cache hit; loop-local counters, index-keyed argument dicts and in-place stream
  writes are either recomputed every layer or caught by the transport guard. Container mutation
  shapes include `values.append(x)`, `values[i] = x`, `values += [x]` and the rebinding form `values
  = values + [x]`. Guarded and nested statements are included because v2 runs the loop body for
  every block.

  :param loop: The loop to scan.
  :param stream_paths: Paths carrying the evolving hidden/encoder streams.
  :param evolving_targets: Paths that are stream targets rather than accumulators.
  :param loop_targets: Names bound by the loop header.
  :param stack_name: Dotted attribute path of the block stack, when known.
  :param aliases: Local alias names for the stack.
  :param state_attrs: Attributes the block updates in its methods; None means any attribute.
  :returns: Mapping of accumulated path to `(lineno, source)`.
  """

  mutated: Dict[str, Tuple[int, str]] = {}
  block_state_paths = _loop_block_state_paths(loop, loop_targets, stack_name, aliases, state_attrs)

  def depends_on_state(expr: Optional[ast.AST]) -> bool:
    if _expr_depends_on_stream(expr,
                               stream_paths,
                               loop_targets,
                               stack_name,
                               aliases,
                               block_state=True,
                               state_attrs=state_attrs):
      return True
    return bool(_reference_paths(expr) & block_state_paths)

  def record(path: Optional[str], node: ast.AST, source: str) -> None:
    if path and path not in evolving_targets:
      mutated.setdefault(path, (node.lineno, source))

  def visit(statements: List[ast.stmt]) -> None:
    for statement in statements:
      source = ast.unparse(statement)
      if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        value = statement.value
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        if depends_on_state(value):
          for target in targets:
            for leaf in _assignment_targets(target):
              if isinstance(leaf, ast.Subscript):
                base = _subscript_base_path(leaf.value)
                record(base, leaf, source)
              else:
                path = _attribute_path(leaf)
                if path is None or path in evolving_targets:
                  continue
                if isinstance(statement, ast.AugAssign) or (path in _reference_paths(value)):
                  record(path, leaf, source)
      for expression in _statement_expressions(statement):
        for node in ast.walk(expression):
          if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute)
              or node.func.attr not in _V2_MUTATING_METHODS):
            continue
          path = _subscript_base_path(node.func.value)
          if path is None or path in evolving_targets:
            continue
          arguments = list(node.args) + [keyword.value for keyword in node.keywords]
          if any(depends_on_state(argument) for argument in arguments):
            record(path, node, source)
      for child in _nested_statement_blocks(statement):
        visit(child)

  visit(loop.body)
  return mutated


def _attribute_path(node: ast.AST) -> Optional[str]:
  """Dotted path of a name or attribute chain, e.g. `buf` or `self.buf`.

  :param node: Expression to flatten.
  :returns: The path, or None for anything that is not a plain name chain.
  """

  parts: List[str] = []
  while isinstance(node, ast.Attribute):
    parts.append(node.attr)
    node = node.value
  if not isinstance(node, ast.Name):
    return None
  parts.append(node.id)
  return ".".join(reversed(parts))


def _subscript_base_path(node: ast.AST) -> Optional[str]:
  """Dotted path of the container a nested subscript writes into.

  :param node: Base expression of a subscript target.
  :returns: The container path, or None when it is not a name/attribute chain.
  """

  while isinstance(node, ast.Subscript):
    node = node.value
  return _attribute_path(node)


def _path_alias_groups(tree: ast.AST, protected: frozenset = frozenset()) -> Dict[str, Set[str]]:
  """Group paths that a simple assignment aliases to one another.

  `folder = collected` makes both names refer to the same container, so a mutation recorded on one
  must match a consumption of the other. `slot = buffers["out"]` is grouped with the container's
  base path `buffers`, because both accumulation and consumption paths are recorded against that
  base.

  :param tree: Parsed function source.
  :param protected: Paths (the evolving streams) that must not join an alias group.
  :returns: Mapping from each aliased path to every path in its group.
  """

  parent: Dict[str, str] = {}

  def find(path: str) -> str:
    parent.setdefault(path, path)
    while parent[path] != path:
      parent[path] = parent[parent[path]]
      path = parent[path]
    return path

  def union(left: str, right: str) -> None:
    if left in protected or right in protected:
      return
    root_left, root_right = find(left), find(right)
    if root_left != root_right:
      parent[root_right] = root_left

  for node in ast.walk(tree):
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
      continue
    target = node.targets[0]
    if not isinstance(target, (ast.Name, ast.Attribute)):
      continue
    target_path = _attribute_path(target)
    value_path = None
    if isinstance(node.value, (ast.Name, ast.Attribute)):
      value_path = _attribute_path(node.value)
    elif (isinstance(node.value, ast.Subscript) and isinstance(node.value.slice, ast.Constant)
          and isinstance(node.value.slice.value, str)):
      value_path = _subscript_base_path(node.value)
    if target_path and value_path and target_path != value_path:
      union(target_path, value_path)

  groups: Dict[str, Set[str]] = {}
  for path in parent:
    groups.setdefault(find(path), set()).add(path)
  aliases: Dict[str, Set[str]] = {}
  for group in groups.values():
    if len(group) > 1:
      for path in group:
        aliases[path] = group
  return aliases


def _alias_closure(paths: Set[str], aliases: Dict[str, Set[str]]) -> Set[str]:
  """Expand paths with every alias that shares the same container.

  :param paths: Paths to expand.
  :param aliases: Alias groups from :func:`_path_alias_groups`.
  :returns: The expanded path set.
  """

  expanded = set(paths)
  for path in list(paths):
    expanded |= aliases.get(path, set())
  return expanded


def _loop_derived_consumers(loop: ast.For, consumed: Set[str], aliases: Dict[str,
                                                                             Set[str]]) -> Set[str]:
  """Add loop-body values whose derived result is consumed after the loop.

  A collection consumed only through a loop-local value -- `total = sum(collected)` inside the
  loop, `return total` after it -- still makes the accumulation observable, so propagate
  consumption backwards through loop-body assignments.

  :param loop: The `for` loop to inspect.
  :param consumed: Paths read after the loop.
  :param aliases: Alias groups from :func:`_path_alias_groups`.
  :returns: The expanded consumed path set.
  """

  known = _alias_closure(consumed, aliases)
  changed = True
  while changed:
    changed = False
    for statement in ast.walk(loop):
      if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        continue
      targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
      target_paths = {path for target in targets for path in _target_paths_for_assignment(target)}
      if not _alias_closure(target_paths, aliases) & known:
        continue
      added = _alias_closure(_reference_paths(statement.value), aliases) - known
      if added:
        known |= added
        changed = True
  return known


def _names_read_after_loop(loop: ast.AST, tree: Optional[ast.AST] = None) -> Set[str]:
  """Paths the enclosing function reads once the loop has finished.

  A per-layer accumulation only corrupts a result when something consumes it afterwards: while the
  loop runs, cache v2 hands every skipped block the same reconstructed tensor, so a collection that
  nobody reads afterwards stays correct. The statements after the loop are collected along the chain
  of enclosing bodies, so a loop nested in an `if` or a `with` still sees the consumer that follows
  the enclosing block. A local function or lambda defined in the same function is expanded to the
  names it reads when its own name is read after the loop, which catches a closure consumer defined
  before the loop.

  :param loop: The loop to scan.
  :param tree: Parsed source of the enclosing function, for local closure expansion.
  :returns: Dotted paths loaded after the loop.
  """

  read: Set[str] = set()
  node: ast.AST = loop
  while node is not None:
    parent_body = getattr(node, "_cache_dit_parent_body", None)
    if not parent_body:
      break
    try:
      position = parent_body.index(node)
    except ValueError:
      break
    for statement in parent_body[position + 1:]:
      for sub in ast.walk(statement):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
          read.add(sub.id)
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
          path = _attribute_path(sub)
          if path:
            read.add(path)
    node = getattr(node, "_cache_dit_parent_node", None)
  if tree is None or not read:
    return read
  function_reads: Dict[str, Set[str]] = {}

  def _loaded_names(nodes: List[ast.AST]) -> Set[str]:
    names: Set[str] = set()
    for root in nodes:
      for sub in ast.walk(root):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
          names.add(sub.id)
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
          path = _attribute_path(sub)
          if path:
            names.add(path)
    return names

  for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      function_reads.setdefault(node.name, set()).update(_loaded_names(node.body))
    elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
      for target in node.targets:
        if isinstance(target, ast.Name):
          function_reads.setdefault(target.id, set()).update(_loaded_names([node.value.body]))
  changed = True
  while changed:
    changed = False
    for name in list(read):
      for dependency in function_reads.get(name, ()):
        if dependency not in read:
          read.add(dependency)
          changed = True
  return read


def _check_v2_loop_body_accumulation(transformer: torch.nn.Module,
                                     stack_name: str,
                                     stream_names: Tuple[str, ...] = _STREAM_ARGS) -> Set[str]:
  """Reject consumed per-layer accumulation and return per-layer read argument names.

  Cache v2 wraps each block in place and leaves the upstream loop running, so the loop-body
  statements v1 rejects are still executed per block here. What v2 cannot reproduce is the *value*
  a skipped block hands back: it replays the reconstructed tensor by identity, so a collection
  filled inside the loop ends up holding one value for every skipped layer instead of each layer's
  own output. Nothing of that is observable in the probe calls -- the block inputs keep their
  identity, so v2's transport guard never fires -- which is why the loop body is read statically.

  Only accumulation read after the loop is refused. An unused accumulation is harmless under v2,
  and refusing it would give back the loop-body support that separates v2 from v1.

  :param transformer: Transformer whose methods are inspected.
  :param stack_name: Dotted attribute path of the block list.
  :param stream_names: Block parameter names carrying the cacheable streams.
  :returns: Names read per layer in block loops (`_loop_read_names`), empty when no block loop found.
  :raises ValueError: When a per-layer collection is read after the loop.
  """

  details: List[str] = []
  seen: Set[Tuple[int, str]] = set()
  read_names: Set[str] = set()
  parsed: List[Tuple[str, ast.AST]] = []
  for function in _stack_methods(transformer):
    try:
      source = inspect.getsource(function)
    except (OSError, TypeError):
      continue
    try:
      tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
      continue
    _annotate_parent_bodies(tree)
    parsed.append((function.__name__, tree))
  self_reads: List[Set[str]] = []
  for _, tree in parsed:
    reads: Set[str] = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        path = _attribute_path(node)
        if path and path.startswith("self."):
          reads.add(path)
    self_reads.append(reads)
  state_attrs = _block_state_attributes(transformer, stack_name)
  found_loop = False
  for index, (method_name, tree) in enumerate(parsed):
    other_self_reads = (set().union(*(reads for position, reads in enumerate(self_reads)
                                      if position != index)) if len(parsed) > 1 else set())
    protected = frozenset(stream_names)
    aliases = _path_alias_groups(tree, protected)
    stack_aliases = frozenset(_stack_aliases(tree, stack_name))
    for node in ast.walk(tree):
      if not _is_block_loop(node, stack_name, stack_aliases):
        continue
      found_loop = True
      read_names |= _loop_read_names(node)
      consumed = _names_read_after_loop(node, tree=tree)
      loop_targets = _block_target_names(node, stack_name, stack_aliases)
      stream_paths, evolving_targets = _loop_stream_state(node,
                                                          loop_targets,
                                                          stream_names,
                                                          stack_name=stack_name,
                                                          aliases=stack_aliases)
      accumulated = _stream_accumulation_paths(node,
                                               stream_paths,
                                               evolving_targets,
                                               loop_targets,
                                               stack_name=stack_name,
                                               aliases=stack_aliases,
                                               state_attrs=state_attrs)
      if other_self_reads:
        self_accumulated = {name for name in accumulated if name.startswith("self.")}
        consumed |= other_self_reads & self_accumulated
      consumed = _loop_derived_consumers(node, consumed, aliases)
      for name, (lineno, code) in sorted(accumulated.items()):
        if name in consumed and (lineno, name) not in seen:
          seen.add((lineno, name))
          details.append(f"{method_name} line {lineno} `{code}` fills '{name}' per layer, and "
                         f"'{name}' is read after the loop")

  if not found_loop:
    logger.warning(f"No `for`/`while` loop over '{stack_name}' found in "
                   f"{transformer.__class__.__name__}, so its loop body is not checked statically "
                   "(loops written as comprehensions or inside external helper methods are also "
                   "not covered by this static check).")
    return set()
  if not details:
    return read_names

  raise ValueError(
    f"Stack '{stack_name}' cannot be cached in v2: the loop over it accumulates per-layer "
    f"state that is read afterwards -- {'; '.join(details)}. Cache v2 replays the cached residual "
    "by identity, so every skipped block hands the loop the same reconstructed tensor and the "
    "collection collapses onto one value for all of them. Exclude the stack with "
    "`exclude_blocks_names`, set the block adapter manually, or register an adapter whose "
    "`V2Contract(force_compute_all=True)` computes every layer.")


def _annotate_parent_bodies(tree: ast.AST) -> None:
  """Record the statement list and owner each node lives in, so a loop can look past itself.

  :param tree: Parsed function source.
  """

  for node in ast.walk(tree):
    for field in ("body", "orelse", "finalbody"):
      statements = getattr(node, field, None)
      if isinstance(statements, list):
        for statement in statements:
          statement._cache_dit_parent_body = statements
          statement._cache_dit_parent_node = node


def _parameter_aliases(transformer: torch.nn.Module) -> Dict[str, str]:
  """Map a local name of the forward to the parameter it was derived from.

  A loop reads `controlnet_block_index_map`, which the forward built from
  `block_controlnet_hidden_states` before the loop; resolving one level of aliasing is what lets a
  guard watch the parameter the caller actually controls.

  :param transformer: Transformer whose forward is read.
  :returns: Mapping of local name to parameter name, empty when the source can not be read.
  """

  try:
    signature = inspect.signature(transformer.forward)
    source = inspect.getsource(transformer.forward)
  except (OSError, TypeError, ValueError):
    return {}
  try:
    tree = ast.parse(textwrap.dedent(source))
  except SyntaxError:
    return {}

  parameters = set(signature.parameters)
  aliases: Dict[str, str] = {}
  for node in ast.walk(tree):
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
      continue
    target = node.targets[0]
    if not isinstance(target, ast.Name):
      continue
    referenced = {
      sub.id
      for sub in ast.walk(node.value)
      if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }
    hits = referenced & parameters
    if len(hits) == 1:
      aliases[target.id] = next(iter(hits))
  return aliases


def _check_loop_body_source(transformer: torch.nn.Module, stack_name: str) -> Set[str]:
  """Reject a stack whose loop body carries statements beyond calling the block.

  The probe sees the tensors a block receives and returns, but not the Python around the call:
  state accumulated between blocks (`skips.append(...)`) simply never runs once the wrapper
  collapses the loop. Nothing of that leaves a trace in the observed calls, so the loop body itself
  is read. The loop does not have to live in `forward`: AnyFlow-FAR and Wan-Animate-2 run theirs in
  a helper, so every method of the transformer is scanned.

  :param transformer: Transformer whose methods are inspected.
  :param stack_name: Dotted attribute path of the block list.
  :returns: Names the loop body reads from outside the loop, which the probe may never have taken.
  :raises ValueError: When the loop body does more than call the block and unpack its outputs.
  """

  loops: List[ast.For] = []
  for function in _stack_methods(transformer):
    try:
      source = inspect.getsource(function)
    except (OSError, TypeError):
      continue
    try:
      tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
      continue
    loops += [
      node for node in ast.walk(tree) if isinstance(node, ast.For)
      and _iterates_stack(node.iter, stack_name) and _uses_loop_target(node)
    ]

  if not loops:
    logger.info(f"No `for` loop over '{stack_name}' found in "
                f"{transformer.__class__.__name__}, so its loop body is not checked statically.")
    return set()

  branch_names: Set[str] = set()
  for loop in loops:
    branch_names |= _loop_read_names(loop)

  violations = [violation for loop in loops for violation in _loop_body_violations(loop)]
  if not violations:
    return branch_names

  details = "; ".join(f"line {lineno} `{code}` {reason}" for lineno, code, reason in violations)
  raise ValueError(
    f"Stack '{stack_name}' cannot be cached: the `for` loop over it carries work that a "
    f"cached-blocks wrapper would drop -- {details}. The wrapper replaces the block list with a "
    "single element, so the loop body runs exactly once and every per-layer effect in it happens "
    "once instead of once per block. Register a PatchFunctor that moves the operation into the "
    "block forward, exclude the stack with `exclude_blocks_names`, or set the block adapter "
    "manually.")


def _check_loop_body_invariants(calls: List[ProbeCall], stack_name: str) -> None:
  """Reject a stack whose block loop carries operations a cached-blocks wrapper cannot reproduce.

  The wrapper replaces the whole block list with a single element, so the upstream
  `for block in blocks:` runs once and everything else in its body -- per-layer arguments, state
  accumulated between blocks -- never executes. Such a loop does not fail loudly: every block then
  receives the first layer's value and the output is silently wrong.

  An argument that is loop-invariant in a cacheable stack therefore has to look the same in every
  call. Only the evolving streams (`hidden_states`, `encoder_hidden_states`) are exempt, and only
  scalar arguments are compared by value: a tensor by its id, anything else by the structure and
  leaf ids of :func:`auto_probe._object_fingerprint`, which tells a container rebuilt per layer out
  of the same elements from one the loop rewrites per layer.

  The three kinds share one bucket per argument name. An argument that is a tensor on some layers and
  `None` on others would otherwise look constant in each bucket alone, which is how LTX-2's
  `perturbation_mask` reaches only its STG layers.

  :param calls: Probe calls of the stack, in container order.
  :param stack_name: Stack name, used in error messages.
  :raises ValueError: When a non-stream argument changes from block to block.
  """

  # A stream is exempt from the argument checks and judged by its identity chain instead. The
  # named streams always qualify; a second evolving stream is discovered from the calls, so LTX-2's
  # `audio_hidden_states` is exempted too while a constant `encoder_hidden_states` is not a stream
  # by name alone and has to stay constant.
  discovered = _chain_stream_names(calls)
  streams = discovered | set(_STREAM_ARGS)

  # The slots the wrapper binds are judged from the call form alone, so a single-block stack is
  # checked too: the wrapper re-calls it positionally whatever its length.
  details = _unthreaded_streams(calls, discovered)
  if len(calls) < 2:
    if details:
      raise ValueError(
        f"Stack '{stack_name}' cannot be cached: the wrapper can not call its blocks the way the "
        f"loop does -- {'; '.join(details)}. Set the block adapter manually.")
    return

  # An argument the loop hands to some blocks and not to others is per-layer state too: the wrapper
  # passes what the single collapsed iteration built, so a block that never asked for the argument
  # would receive it. The ledger therefore records "not bound at all" as a value of its own.
  names = set()
  for call in calls:
    names |= set(_tensor_inputs(call)) | set(_scalar_inputs(call)) | set(_object_inputs(call))

  entries: Dict[str, set] = {}
  for name in names - streams:
    values = set()
    for call in calls:
      marker = _received_argument(call, name)
      values.add(marker if marker is not None else ("unbound", ))
    entries[name] = values

  for name in sorted(entries):
    values = entries[name]
    if len(values) < 2:
      continue
    kinds = {value[0] for value in values}
    if "unbound" in kinds:
      details.append(f"argument '{name}' is not passed to every block call, so the wrapper would "
                     "hand it to blocks that never asked for it")
      continue
    if len(kinds) > 1:
      details.append(f"argument '{name}' changes kind across the {len(calls)} block calls "
                     f"({', '.join(sorted(kinds))})")
    elif kinds == {"tensor"}:
      details.append(f"argument '{name}' is a different tensor in each of the {len(calls)} block "
                     "calls")
    elif kinds == {"scalar"}:
      details.append(f"argument '{name}' has a different value in each of the {len(calls)} block "
                     f"calls ({sorted(values, key=repr)!r})")
    else:
      # A per-layer KV cache is neither a tensor nor a scalar, so its structure and leaf ids are
      # what is compared. Two calls handing the block different ones is the shape that collapses
      # every layer onto layer 0's cache.
      details.append(f"argument '{name}' is a different object in each of the {len(calls)} block "
                     "calls")

  # A stream is exempt from the checks above, so its identity chain is checked instead: whatever
  # block i returns must be what block i+1 receives. Bria-Fibo rebuilds `encoder_hidden_states`
  # from a per-layer slice, which no argument-level check sees.
  details += _broken_stream_chains(calls, streams)

  if not details:
    return

  raise ValueError(
    f"Stack '{stack_name}' cannot be cached: its block loop carries per-layer state that a "
    f"cached-blocks wrapper would drop -- {'; '.join(details)}. The wrapper replaces the block "
    "list with a single element, so the loop body runs exactly once and every block would receive "
    "the first layer's value. Register a PatchFunctor that moves the operation into the block "
    "forward, exclude the stack with `exclude_blocks_names`, or set the block adapter manually.")


def _chain_stream_names(calls: List[ProbeCall]) -> set:
  """Names of arguments a block hands straight to the next one.

  :param calls: Probe calls of the stack, in container order.
  :returns: The argument names that flow from one block's output into the next block's input.
  """

  names = set()
  for current, following in zip(calls, calls[1:]):
    for name, tensor_id in _tensor_inputs(following).items():
      if tensor_id in current.outputs:
        names.add(name)
  return names


def _received_argument(call: ProbeCall, name: str) -> Optional[Tuple]:
  """What one call bound to `name`, as a marker two calls can be compared by.

  `None` means the block does not take that argument at all. An argument bound to `None` reads as
  `("scalar", "NoneType", None)`, and the two must not be conflated: Bria-Fibo2 hands most blocks
  `None` and only its injection layers a slice, so treating both as "absent" would drop the pair
  that carries the per-layer change.

  :param call: Probe call to read.
  :param name: Block parameter name.
  :returns: A comparable marker, or `None` when the call does not bind the parameter.
  """

  tensors = _tensor_inputs(call)
  if name in tensors:
    return ("tensor", tensors[name])
  objects = _object_inputs(call)
  if name in objects:
    return ("object", objects[name])
  scalars = _scalar_inputs(call)
  if name in scalars:
    return ("scalar", type(scalars[name]).__name__, scalars[name])
  return None


def _broken_stream_chains(calls: List[ProbeCall], streams: set) -> List[str]:
  """Pairs of adjacent calls where a stream does not flow straight from one block to the next.

  Every stream is traced, including the hidden states of a single-output stack: a loop that rewrites
  the stream between two blocks loses that operation once collapsed, and Sana's controlnet residual
  does exactly that on a block that returns the hidden states alone. A stream the loop never touches
  is skipped -- the next block receives the very object the previous one received, so the collapsed
  loop drops nothing, whether or not the block returns that stream. LTX-2 keeps handing its blocks
  the same `encoder_hidden_states` while returning two other streams, and Bria-Fibo2 re-slices that
  same argument per layer, which no argument-level check sees.

  :param calls: Probe calls of the stack, in container order.
  :param streams: Argument names treated as streams.
  :returns: One message per broken pair.
  """

  messages = []
  for index, (current, following) in enumerate(zip(calls, calls[1:])):
    for name in sorted(streams):
      received = _received_argument(following, name)
      if received == _received_argument(current, name):
        # Handed straight through, so collapsing the loop loses nothing. An argument the next block
        # does not bind at all compares equal only when this block did not bind it either, which
        # keeps a stream some layers pass and others leave to the default out of the exemption.
        continue
      if received is not None and received[0] == "tensor" and received[1] in current.outputs:
        continue
      messages.append(f"'{name}' is rebuilt between block {index} and block {index + 1}: the "
                      f"next block does not receive what the previous one returned")
  return messages


def _encoder_slot_binds(call: ProbeCall) -> bool:
  """Whether the wrapper's encoder slot lands on the block's own encoder parameter.

  The base wrapper re-calls a block as `block(hidden_slot, encoder_slot, *args, **kwargs)`. A
  positional call is safe whatever the block's parameter names are, because the slot takes the very
  argument the loop put at that index and hands it back at the same index. A keyword call is only
  safe when the parameter at that index is the encoder itself -- otherwise the value lands on a
  different parameter.

  :param call: Probe call to read.
  :returns: Whether binding the encoder slot reproduces the original call.
  """

  positional = call.positional_names
  keyword = set(call.tensor_kwargs) | set(call.scalar_kwargs) | set(call.object_kwargs)
  if ENCODER_STATES_KEY not in keyword:
    return True
  return len(positional) > 1 and positional[1] == ENCODER_STATES_KEY


def _unthreaded_streams(calls: List[ProbeCall], discovered: set) -> List[str]:
  """What the collapsed loop can not carry from one block to the next.

  The wrapper replaces the block list with a single element and re-calls that element as
  `block(hidden_slot, encoder_slot, *args, **kwargs)`. `CachedBlocks_Pattern_Base` hands the block
  its encoder slot whenever the block takes an encoder at all, so the slot has to exist and to be
  the right parameter even for a single-output stack; only a two-output stack has that slot fed
  back, which is what makes an evolving stream outside it fatal. Every other argument is passed
  through unchanged, so an argument that evolves from block to block would reach every block as the
  first block's value. A stack whose second evolving stream sits outside those slots is therefore
  rejected rather than cached -- that is what `LTX2PatchFunctor` exists for, and what the plain
  wrapper would freeze instead.

  A slot the upstream call passes by keyword lands on the right parameter only when that parameter
  is also the block's positional one at the same index, since the wrapper re-calls positionally.
  LTX-2 passes everything by keyword, which is why its functor rewrites the call. The same holds
  for a positional call that hands the stream over at another index: the wrapper binds its first
  slot to whatever the upstream call put first.

  :param calls: Probe calls of the stack, in container order.
  :param discovered: Argument names that evolve from one block's output into the next block's input.
  :returns: One message per stream the wrapper can not thread.
  """

  first = calls[0]
  positional = first.positional_names
  keyword = set(first.tensor_kwargs) | set(first.scalar_kwargs) | set(first.object_kwargs)
  has_encoder = ENCODER_STATES_KEY in _tensor_inputs(first)
  threads_encoder = has_encoder and len(first.outputs) == 2
  # A single-output stack whose encoder slot would land on another parameter is inferred as
  # `Pattern_3`, which binds no encoder slot at all, so there is nothing to check there.
  binds_encoder_slot = has_encoder and (threads_encoder or _encoder_slot_binds(first))

  messages = []
  # Without a readable signature there is nothing to check the slots against; the argument-level
  # checks still run.
  if positional:
    if positional[0] != HIDDEN_STATES_KEY:
      messages.append(f"'{HIDDEN_STATES_KEY}' is not the block's first positional parameter "
                      f"({positional}), which is where the wrapper binds the hidden slot")
    if binds_encoder_slot:
      if len(positional) < 2 and not first.has_var_args:
        messages.append(f"the wrapper binds an encoder slot but the block takes only {positional} "
                        "positionally and has no `*args`, so its second argument does not exist")
      elif (len(positional) > 1 and ENCODER_STATES_KEY in keyword
            and positional[1] != ENCODER_STATES_KEY):
        messages.append(f"'{ENCODER_STATES_KEY}' is passed by keyword while the wrapper calls the "
                        f"block positionally, so it would land on '{positional[1]}'")

  # The wrapper threads whatever sits in its two slots, which for a positional call is the
  # parameter at that index and for a keyword call is the name the wrapper itself binds.
  threaded = {positional[0] if positional else HIDDEN_STATES_KEY}
  if threads_encoder:
    threaded.add(positional[1] if len(positional) > 1 else ENCODER_STATES_KEY)
  for name in sorted(discovered - threaded):
    messages.append(f"'{name}' evolves from block to block but the wrapper only threads "
                    f"{sorted(threaded)}, so every block would receive the first block's value")
  return messages


def _infer_hidden_output_index(
  calls: List[ProbeCall],
  stack_name: str,
  hidden_name: str = HIDDEN_STATES_KEY,
) -> int:
  """Decide which of a block's two tensor outputs carries the hidden states.

  The tensor identity chain inside the stack is the signal: whatever the next block receives as
  `hidden_states` is the hidden output. A single-block stack has no next block, so shape matching
  against the block's own `hidden_states` input decides there. In a multi-block stack a broken
  chain means the loop body reshapes or combines the stream between two blocks, which a
  cached-blocks wrapper cannot reproduce, so it is rejected rather than guessed. When neither
  signal is conclusive the pattern is ambiguous and must not be guessed either.

  :param calls: Probe calls of the stack, in container order.
  :param stack_name: Stack name, used in error messages.
  :returns: Index of the hidden-states output.
  """

  broken = []
  hidden_index = None
  for index, (current, following) in enumerate(zip(calls, calls[1:])):
    next_hidden_id = _hidden_states_id(following, hidden_name)
    if next_hidden_id is None:
      broken.append(f"block {index + 1} receives no '{hidden_name}'")
      continue
    matching = [
      position for position, output_id in enumerate(current.outputs) if output_id == next_hidden_id
    ]
    # The same tensor object in both slots carries no ordering information: a block that returns
    # `encoder_hidden_states = hidden_states` would otherwise be read as "hidden first".
    if len(matching) == 1:
      if hidden_index is None:
        hidden_index = matching[0]
      continue
    broken.append(f"block {index + 1} does not receive what block {index} returned")

  # Every pair is judged before anything is returned: a loop that rewrites the stream between two
  # blocks loses that operation once collapsed, even when the rest of the chain is intact.
  if broken and len(calls) > 1:
    raise ValueError(
      f"Stack '{stack_name}' cannot be cached: the loop body transforms '{hidden_name}' "
      f"between blocks ({'; '.join(broken)}). The wrapper replaces the block list with a single "
      "element, so the loop body runs exactly once and that per-layer operation would happen "
      "once instead of once per block. Register a PatchFunctor that moves it into the block "
      "forward, exclude the stack with `exclude_blocks_names`, or set the block adapter manually.")

  if hidden_index is not None:
    return hidden_index

  first = calls[0]
  input_hidden_id = _hidden_states_id(first, hidden_name)
  output_shapes = [first.shapes.get(output_id) for output_id in first.outputs]
  if input_hidden_id is not None and len(first.outputs) == 2:
    input_shape = first.shapes.get(input_hidden_id)
    # Shape matching only carries information when the two outputs actually differ. Two
    # same-shaped outputs make the order unobservable, and picking one would install a wrapper
    # that swaps the streams.
    if output_shapes[0] != output_shapes[1]:
      matching = [index for index, shape in enumerate(output_shapes) if shape == input_shape]
      if len(matching) == 1:
        return matching[0]

  raise ValueError(
    f"Can not decide which output of stack '{stack_name}' carries the hidden states: "
    f"no unambiguous in-stack tensor identity chain and output shapes {output_shapes} do not "
    f"identify one output against the hidden-states input. Set the block adapter manually, or "
    f"pass `probe_inputs` that exercise the full stack.")


def _infer_pattern(
  calls: List[ProbeCall],
  stack_name: str,
  hidden_name: str = HIDDEN_STATES_KEY,
  encoder_name: Optional[str] = ENCODER_STATES_KEY,
) -> ForwardPattern:
  """Infer the `ForwardPattern` of one stack from its probe calls.

  :param calls: Probe calls of the stack, in container order.
  :param stack_name: Stack name, used in error messages.
  :param hidden_name: Block parameter carrying the hidden stream.
  :param encoder_name: Block parameter carrying the encoder stream, or None for hidden-only.
  :returns: The inferred pattern.
  """

  first = calls[0]
  inputs = _tensor_inputs(first)
  if hidden_name not in inputs:
    raise ValueError(f"Stack '{stack_name}' does not receive '{hidden_name}' "
                     f"(observed tensor inputs: {sorted(inputs)}). "
                     "cache-dit block patterns require it; set the block adapter manually.")

  has_encoder = encoder_name is not None and encoder_name in inputs
  num_outputs = len(first.outputs)

  if not first.output_is_sequence and num_outputs != 1:
    raise ValueError(f"Stack '{stack_name}' returned a non-sequence with {num_outputs} tensor "
                     f"outputs ({first.output_kinds}); no supported pattern matches.")

  if num_outputs == 1:
    # A wrapper unpacks a two-element sequence, so a one-element tuple (or a tuple carrying a
    # non-tensor) would break at run time rather than at install time.
    if first.output_is_sequence:
      raise ValueError(f"Stack '{stack_name}' returned a sequence with one tensor output "
                       f"({first.output_kinds}), which the cached-blocks wrapper can not unpack. "
                       "Use a PatchFunctor or set the block adapter manually.")
    # A single-output block feeds nothing back, so the wrapper only has to thread the hidden states.
    # `Pattern_2` additionally hands the block an encoder slot, which is only correct when that slot
    # lands on the block's encoder parameter; `StableAudioDiTBlock` takes `attention_mask` second and
    # passes its encoder by keyword, so it is a `Pattern_3` stack.
    if has_encoder and _encoder_slot_binds(first):
      return ForwardPattern.Pattern_2
    return ForwardPattern.Pattern_3

  if num_outputs == 2:
    hidden_index = _infer_hidden_output_index(calls, stack_name, hidden_name)
    return_h_first = hidden_index == 0
    if has_encoder:
      return (ForwardPattern.Pattern_0 if return_h_first else ForwardPattern.Pattern_1)
    return (ForwardPattern.Pattern_4 if return_h_first else ForwardPattern.Pattern_5)

  raise ValueError(f"Stack '{stack_name}' returned {num_outputs} tensor outputs "
                   f"({first.output_kinds}), which no supported forward pattern describes. "
                   "Use a PatchFunctor or set the block adapter manually.")


def _takes_4d_hidden_states(transformer: torch.nn.Module) -> bool:
  """Decide whether a transformer expects `hidden_states` as a 4D latent.

  The FLUX family takes pre-patchified `(B, seq, C)` tokens, while Qwen-Image and the other
  pixel-unshuffle transformers take `(B, C, H, W)` and patchify inside the forward. The forward's
  own source is the authority: only a 4D forward indexes the spatial dims of `hidden_states`.

  :param transformer: Transformer module to inspect.
  :returns: `True` when the forward expects a 4D latent.
  """

  try:
    source = inspect.getsource(transformer.forward)
  except (OSError, TypeError):
    return False
  return bool(re.search(r"hidden_states\.shape\[2\]|hidden_states\.shape\[-2\]", source))


def _takes_5d_hidden_states(transformer: torch.nn.Module) -> bool:
  """Decide whether a transformer expects `hidden_states` as a 5D video latent.

  Video transformers unpack the rank off the forward source with exactly five target names
  (`batch_size, num_channels, num_frames, height, width = hidden_states.shape`, tuple/list
  targets, parenthesized or multiline), which separates them from the 4D pixel-unshuffle
  forwards. The AST assignment check requires the right-hand side to be `hidden_states.shape`,
  so `pose_hidden_states.shape` and six-name unpacks do not match. This takes precedence over
  the 4D rule for Wan-Animate and Latte, whose forwards satisfy both.

  :param transformer: Transformer module to inspect.
  :returns: `True` when the forward expects a 5D latent.
  """

  try:
    source = inspect.getsource(transformer.forward)
    tree = ast.parse(textwrap.dedent(source))
  except (OSError, TypeError, ValueError, SyntaxError):
    return False
  for node in ast.walk(tree):
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
      continue
    target = node.targets[0]
    value = node.value
    if (isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 5
        and all(isinstance(elt, ast.Name) for elt in target.elts)
        and isinstance(value, ast.Attribute) and value.attr == "shape"
        and isinstance(value.value, ast.Name) and value.value.id == "hidden_states"):
      return True
  return False


def _patch_size_axes(value: Any) -> Tuple[int, int, int]:
  """Normalize a config `patch_size` to `(p_t, p_h, p_w)`.

  Image transformers use a scalar patch size for the spatial dims, video transformers declare
  all three axes, and loaded configs may carry the value as a list rather than a tuple.

  :param value: `patch_size` read from the transformer config.
  :returns: Positive patch sizes per temporal, height and width axis.
  """

  if value is None:
    return 1, 1, 1
  if isinstance(value, int) and not isinstance(value, bool):
    if value <= 0:
      raise ValueError(f"patch_size must be positive, got {value!r}.")
    return 1, value, value
  if isinstance(value, (tuple, list)):
    axes = tuple(value)
    if len(axes) == 2:
      axes = (1, *axes)
    if (len(axes) == 3
        and all(isinstance(axis, int) and not isinstance(axis, bool) and axis > 0
                for axis in axes)):
      return axes
  raise ValueError("patch_size must be an int, a 2-element sequence, or a 3-element sequence "
                   f"of positive ints, got {value!r}.")


class _ProbeCaptured(Exception):
  """Sentinel that stops `probe_fn` as soon as the transformer inputs are captured.

  A pipeline call would run the whole denoising loop, so the capture hook aborts the run once it
  holds the transformer's first forward arguments.
  """


def _explicit_generators(call_args: Tuple[Any, ...], call_kwargs: Dict[str, Any]) -> List[Any]:
  """Collect every `torch.Generator` the caller passed into a call.

  `fork_rng_for` only covers the global RNG, so an explicit generator -- which the CLI always
  passes -- would keep its advanced state after the capture run and every later same-seed
  generation would differ from a run without auto.

  :param call_args: Positional arguments of the call.
  :param call_kwargs: Keyword arguments of the call.
  :returns: The generators found, in argument order.
  """

  generators: List[Any] = []
  seen: set = set()

  def _visit(value: Any) -> None:
    if isinstance(value, torch.Generator):
      if id(value) not in seen:
        seen.add(id(value))
        generators.append(value)
      return
    # diffusers accepts one generator per batch item, and a caller may nest the call arguments in
    # a dict, so containers are walked rather than only the top level.
    if isinstance(value, (list, tuple, set)):
      for item in value:
        _visit(item)
    elif isinstance(value, dict):
      for item in value.values():
        _visit(item)

  for value in (*call_args, *call_kwargs.values()):
    _visit(value)
  return generators


@contextmanager
def preserve_generator_states(generators: Optional[Sequence[torch.Generator]], ) -> Iterator[None]:
  """Snapshot explicit generators and restore them when the block exits.

  `fork_rng_for` forks the global RNG only, so an explicit `torch.Generator` a caller owns --
  the CLI always passes one -- keeps whatever state a probe advanced it to. Wrapping the probe
  in this context hands the generators back in their pre-probe state, which keeps every later
  same-seed generation identical to a run without auto.

  :param generators: The generators to preserve, possibly empty or `None`.
  """

  states: List[Tuple[torch.Generator, torch.Tensor]] = []
  seen: set = set()
  for generator in generators or ():
    if id(generator) in seen:
      continue
    seen.add(id(generator))
    states.append((generator, generator.get_state()))
  try:
    yield
  finally:
    for generator, state in states:
      generator.set_state(state)


def _capture_transformer_inputs(
  transformers: List[torch.nn.Module],
  probe_fn: Callable[[], Any],
  probe_generators: Optional[Sequence[torch.Generator]] = None,
) -> Dict[str, Any]:
  """Run `probe_fn` far enough to capture a transformer's real forward arguments.

  The pipeline's own logic builds every derived input (latents, ids, rope tables, masks), so this
  avoids asking the user to hand-assemble tensors. The run is aborted right after the capture, so
  no denoising step executes and no activations are kept.

  Every denoiser is hooked and whichever one the pipeline reaches first aborts the run. A staged
  pipeline such as Wan 2.2 only calls its second denoiser once the schedule passes the boundary, so
  waiting for a particular one would mean running a large part of the denoising loop.

  :param transformers: Transformers to capture from, in execution order.
  :param probe_fn: Zero-argument callable that drives the pipeline, e.g.
    `lambda: pipe(prompt="a cat", num_inference_steps=2)`.
  :param probe_generators: Explicit generators whose state is restored after the run. `None`
    keeps the legacy behavior of leaving them advanced.
  :returns: Keyword arguments of the captured `transformer.forward` call.
  """

  captured: Dict[str, Any] = {}

  def _capture_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
    if captured:
      return
    inputs = dict(kwargs)
    signature = inspect.signature(module.forward)
    names = [
      name for name, param in signature.parameters.items()
      if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    ]
    for name, value in zip(names, args):
      inputs[name] = value
    captured.update(inputs)
    raise _ProbeCaptured()

  handles = [
    transformer.register_forward_pre_hook(_capture_hook, with_kwargs=True)
    for transformer in transformers
  ]
  try:
    # `probe_fn` runs the pipeline's front half for real (text encoder, latent sampling), which
    # draws from the global RNG on the pipeline's own device, not necessarily the transformer's.
    with fork_rng_for(transformers[0], all_devices=True):
      # An explicit generator is not covered by `fork_rng_for`, so its state is snapshotted and
      # restored around the probe run: without this, an eager probe would silently change the
      # output of every later same-seed call.
      with preserve_generator_states(probe_generators):
        with torch.no_grad():
          probe_fn()
  except _ProbeCaptured:
    pass
  finally:
    for handle in handles:
      handle.remove()

  if not captured:
    names = ", ".join(transformer.__class__.__name__ for transformer in transformers)
    raise ValueError(f"probe_fn never called {names}.forward, so no transformer inputs could "
                     "be captured. Make sure probe_fn runs the pipeline far enough to reach the "
                     "denoising loop.")
  return captured


def _probe_input_dtype(transformer: torch.nn.Module,
                       first_param: Optional[torch.Tensor] = None) -> torch.dtype:
  """Pick an activation dtype for probe inputs that quantized layers can consume.

  Unquantized models keep ``first_param.dtype`` unchanged. On quantized models,
  ``next(transformer.parameters())`` is often an FP32 norm or FP32 ``wscales`` buffers
  sit next to BF16 activations, so bf16/fp16 weights take priority.

  :param transformer: Transformer to inspect.
  :param first_param: Optional first parameter used for unquantized models.
  :returns: Preferred floating-point dtype for synthesized activations.
  """
  if not has_quantized_modules(transformer):
    return first_param.dtype if first_param is not None else torch.float32
  input_dtype = getattr(transformer, "input_dtype", None)
  if callable(input_dtype):
    input_dtype = input_dtype()
  if isinstance(input_dtype, torch.dtype):
    return input_dtype
  tensors = list(transformer.parameters()) + list(transformer.buffers())
  for t in tensors:
    if t.dtype in (torch.bfloat16, torch.float16):
      return t.dtype
  return torch.bfloat16


def _synthesize_probe_inputs(transformer: torch.nn.Module) -> Dict[str, Any]:
  """Synthesize minimal legal inputs for a transformer forward from its signature and config.

  Batch is 1 and sequences are kept as short as the config allows, so the fake-tensor probe stays
  cheap. Parameters with a default are left to the forward; a required parameter with no known
  rule raises instead of being guessed, because a wrong guess would produce a misleading probe.

  :param transformer: Transformer module whose forward will be probed.
  :returns: Keyword arguments for `transformer.forward`.
  """

  config = getattr(transformer, "config", None)
  signature = inspect.signature(transformer.forward)

  def _config(name: str, default: Any = None) -> Any:
    if config is None:
      return default
    return getattr(config, name, default)

  in_channels = _config("in_channels", 4)
  # Qwen-Image-2.1 names its text conditioning width `context_in_dim` and leaves
  # `joint_attention_dim` unset; the FLUX family does the opposite, while Wan uses `text_dim`.
  joint_dim = (_config("joint_attention_dim", None) or _config("context_in_dim", None)
               or _config("text_dim", None) or 16)
  pooled_dim = _config("pooled_projection_dim", 16)
  patch_t, patch_h, patch_w = _patch_size_axes(_config("patch_size", 1))
  # Token-stream rules below use a scalar patch size; the last axis preserves the existing
  # scalar behavior and keeps FLUX/Qwen `seq_len` and `img_shapes` unchanged.
  patch_size = patch_w
  axes_dims = _config("axes_dims_rope", None)
  num_axes = len(axes_dims) if axes_dims else 3
  first_param = next(transformer.parameters(), None)
  dtype = _probe_input_dtype(transformer, first_param)
  # Synthesized inputs must live where the weights do, otherwise a GPU transformer-only probe
  # fails on a device mismatch.
  device = first_param.device if first_param is not None else torch.device("cpu")

  seq_len = 4 * patch_size
  text_len = 4
  # Video transformers take a 5D `(B, C, T, H, W)` latent and unpack it in the forward; that
  # rank check comes before the 4D rule because Wan-Animate/Latte forwards match both.
  # Qwen-Image and the other pixel-unshuffle transformers take the latent as (B, C, H, W) and
  # patchify it inside the forward; the FLUX family takes pre-patchified (B, seq, C). A 4D rule
  # would break the FLUX family and vice versa, so the shape follows the forward annotation.
  hidden_is_5d = _takes_5d_hidden_states(transformer)
  hidden_is_4d = _takes_4d_hidden_states(transformer)
  # Qwen-Image-2.1 takes a VLM sequence of image slots instead of a latent grid: each masked slot
  # stands for 4 latent tokens, and `img_shapes[-1]` must account for all of them.
  takes_img_mask = "img_mask" in signature.parameters
  img_slots = 2
  grid = 2 * img_slots

  def _tensor(*shape: int) -> torch.Tensor:
    return torch.zeros(*shape, dtype=dtype, device=device)

  def _index(*shape: int) -> torch.Tensor:
    return torch.zeros(*shape, dtype=torch.long, device=device)

  def _flag(*shape: int) -> torch.Tensor:
    return torch.ones(*shape, dtype=torch.bool, device=device)

  # Qwen-Image only accepts a guidance tensor when the checkpoint embeds it; otherwise the
  # forward takes the guidance-free timestep overload. Passing guidance to a model that does not
  # embed it raises inside the timestep embedding, so the rule follows the config.
  guidance_embeds = bool(_config("guidance_embeds", False))

  def _hidden_states_input() -> torch.Tensor:
    if hidden_is_5d:
      return _tensor(1, in_channels, patch_t, 2 * patch_h, 2 * patch_w)
    if hidden_is_4d:
      return _tensor(1, in_channels, seq_len, seq_len)
    if takes_img_mask:
      return _tensor(1, img_slots, in_channels)
    return _tensor(1, seq_len, in_channels)

  rules: Dict[str, Callable[[], Any]] = {
    HIDDEN_STATES_KEY:
    _hidden_states_input,
    ENCODER_STATES_KEY:
    lambda: _tensor(1, text_len, joint_dim),
    "pooled_projections":
    lambda: _tensor(1, pooled_dim),
    "timestep":
    lambda: _tensor(1),
    "timesteps":
    lambda: _tensor(1),
    "target_timestep":
    lambda: _tensor(1),
    "img_ids":
    lambda: _index(seq_len, num_axes),
    "txt_ids":
    lambda: _index(text_len, num_axes),
    "img_shapes": (lambda: [(1, grid, grid)]
                   if takes_img_mask else [(1, seq_len // patch_size, seq_len // patch_size)]),
    "img_mask":
    lambda: _flag(1, img_slots),
    "target_token_mask":
    lambda: _flag(1, seq_len),
    "guidance":
    lambda: _tensor(1) if guidance_embeds else None,
    "attention_mask":
    lambda: torch.ones(1, seq_len, dtype=torch.long, device=device),
    "encoder_hidden_states_mask":
    lambda: torch.ones(1, text_len, dtype=torch.long, device=device),
    "return_dict":
    lambda: False,
  }

  # FLUX.3 only accepts its reference-image ids together with the reference latents, so the pair
  # is synthesized or omitted as a unit. Passing one without the other raises inside the forward.
  if "image_cond_ids" in signature.parameters:
    if "image_cond_hidden_states" in signature.parameters:
      cond_in_channels = _config("cond_in_channels", in_channels)
      rules["image_cond_hidden_states"] = lambda: _tensor(1, seq_len, cond_in_channels)
      rules["image_cond_ids"] = lambda: _index(seq_len, num_axes)
    else:
      rules["image_cond_ids"] = lambda: None

  inputs: Dict[str, Any] = {}
  missing: List[str] = []
  for name, param in signature.parameters.items():
    if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
      continue
    if name in rules:
      inputs[name] = rules[name]()
    elif param.default is not inspect.Parameter.empty:
      continue
    else:
      missing.append(name)

  if missing:
    raise ValueError(f"Can not synthesize probe inputs for {transformer.__class__.__name__}: "
                     f"no rule for required forward argument(s) {missing}. Pass `probe_inputs` "
                     "to AutoBlockAdapter explicitly.")
  return inputs


@dataclasses.dataclass
class AutoBlockAdapter(BlockAdapter):
  """`BlockAdapter` that discovers its block stacks and forward patterns by probing.

  Instead of requiring `blocks`, `blocks_name` and `forward_pattern` up front, this adapter runs
  one fake-tensor forward over the transformer and reads the real block I/O contract off the
  observed calls: which stacks exist, whether each is a clean repeated sequence, what the call
  site passes, and how many tensors each block returns. That is what makes the inference reliable
  where signature inspection is not -- a block may annotate a tuple return while its forward
  returns a single tensor, and a signature cannot say which output carries the hidden states.

  Nothing about the existing `BlockAdapter` or the adapter registry changes: this class is opt-in
  and never widens `BlockAdapterRegister.is_supported()`.

  By default the probe is deferred to the first inference and captures the transformer's real inputs
  from it. `probe_fn`, `probe_inputs` and `probe_now=True` force an eager probe at construction time
  instead; `probe_fn` is the eager form that lets the pipeline build every derived input itself::

    AutoBlockAdapter(pipe=pipe, probe_fn=lambda: pipe(prompt="a cat", num_inference_steps=2))

  The transformer's first forward call is captured from that run and the run is aborted right
  after, so no denoising step executes. `probe_inputs` remains available for transformer-only use.

  Cache mode decides whether extra work in the transformer's block loop is allowed. Cache v1
  collapses the block list into a one-element wrapper, so the upstream `for block in blocks:` loop
  runs once and any other loop-body operations, per-layer arguments or accumulated state would be
  lost. In v1 this adapter therefore rejects such stacks from the probe invariants and AST scan
  (`_check_loop_body_invariants`, `_check_loop_body_source`) and installs a probe guard for
  optional per-layer switches. Cache v2 wraps each block call in place and leaves the transformer
  loop untouched, so loop-body operations keep executing and are not a rejection reason; those
  v1-only checks and the probe guard are skipped. Pattern inference still has to prove the
  per-block I/O contract (for example, a loop that rewrites the hidden stream between blocks
  cannot identify the evolving stream and is still rejected). Auto cache defaults to v2. The
  deferred probe receives the effective mode from `enable_cache` before running; an eager probe
  (`probe_now=True`, `probe_inputs` or `probe_fn`) that targets v1 must pass `cache_mode="v1"` at
  construction. A deferred adapter with explicit `cache_mode="v1"` applies its legacy patch functor
  during construction; an unspecified mode stays unnormalized until `enable_cache` resolves it.
  """

  # Probe inputs for `transformer.forward`: a dict of kwargs or a callable returning one. Only
  # needed to probe eagerly; by default the probe is deferred to the first forward and captures
  # the real inputs from it.
  probe_inputs: Optional[Union[Dict[str, Any], Callable[[], Dict[str, Any]]]] = None

  # Zero-argument callable that drives the pipeline, e.g.
  # `lambda: pipe(prompt="a cat", num_inference_steps=2)`. Setting it probes eagerly at
  # construction time instead of deferring to the first forward.
  probe_fn: Optional[Callable[[], Any]] = None

  # Whether the probe runs under FakeTensorMode. Set False for transformers that derive a tensor
  # shape from tensor values, which fake tensors can not represent.
  probe_fake: bool = True

  # Probe at construction time with synthesized inputs instead of deferring to the first
  # inference. The result is only available when the transformer's real inputs do not matter, e.g.
  # for a transformer whose forward shape is fully described by its signature and config.
  probe_now: bool = False

  # Stack selection. The name filters take precedence so a model that must recompute a stack
  # every step (FLUX.3's per-modality stacks) can opt it out.
  include_blocks_names: Optional[List[str]] = None
  exclude_blocks_names: Optional[List[str]] = None

  # How many discovered stacks to cache when neither filter is given. `all` caches every
  # discovered stack above the size guard below (FLUX.1's double and single stacks are both
  # cached by the handwritten adapter); `longest` keeps its legacy behavior and caches only the
  # longest stack without applying the size guard.
  stacks_policy: str = dataclasses.field(default="all",
                                         metadata={"allowed_values": ["longest", "all"]})

  # Size guard for automatic selection in a multi-stack transformer: stacks shorter than this
  # are skipped (MiniMax-H3's two-block `token_refiner`, Lumina2's refiner stacks), because a
  # short auxiliary stack adds noise to the residual statistics instead of paying for itself.
  # The guard only bites when `stacks_policy="all"` and at least one stack reaches the threshold,
  # so small models made solely of short stacks are still cached as a whole. Set 0 to disable, or
  # name the stack explicitly through `include_blocks_names` to cache it regardless of its size.
  # The default retains FLUX.2-klein-4B's five-block double stream, matching the handwritten
  # adapter; one-block stacks are always excluded from automatic v2 selection as zero-savings.
  min_stack_blocks: int = 4

  # Effective cache implementation, set before probing. Auto cache defaults to v2; an eager probe
  # targeting v1 must pass `cache_mode="v1"` at construction, and a deferred probe inherits the
  # effective mode from `enable_cache`.
  cache_mode: Optional[str] = None

  # Explicit generators the caller wants kept bit-identical across an eager probe. `probe_fn` and
  # a callable `probe_inputs` run caller code that may sample tensors from such a generator, and
  # `torch.random.fork_rng` does not cover it, so the state of every generator listed here is
  # snapshotted before the probe and restored before the real inference. `None` keeps the legacy
  # behavior of leaving the caller's generators advanced. Deferred probes do not need it: they
  # restore the generators found in the first inference's call arguments on their own.
  probe_generators: Optional[Sequence[torch.Generator]] = None

  def __post_init__(self):
    if self.min_stack_blocks < 0:
      raise ValueError(f"min_stack_blocks must be >= 0, got {self.min_stack_blocks}.")
    if not hasattr(self, "_requested_parallel_axes"):
      # Keep the axes of the `enable_cache` call this adapter was built in: a deferred probe runs
      # on the first inference, after the contextvar has been reset, and still has to resolve the
      # same registered contract/surface an eager probe would.
      self._requested_parallel_axes = requested_parallel_axes()
    self._auto_v2_switch_inputs = {}
    if not hasattr(self, "_auto_stack_budget"):
      self._auto_stack_budget = auto_stack_budget()
    if self.skip_post_init:
      return

    # Deferred adapters with no explicit mode resolve auto's default v2 in `enable_cache`, after
    # the caller still has a chance to opt into v1 explicitly.

    # `auto=True` is the legacy spelling of "discover the blocks for me". It now routes here, so it
    # defers to the first inference like every other AutoBlockAdapter.
    self.auto = False

    # Snapshot what the caller asked for before anything overwrites these fields, so the override
    # below can be reported instead of silently applied.
    self._requested_checks = {
      attr: bool(getattr(self, attr, False))
      for attr in ("check_forward_pattern", "check_num_outputs")
    }

    self.maybe_fake_pipe()
    transformers = self._resolve_transformers()
    if not transformers:
      # Nothing to probe yet (registry probing, cfg-only lookup): keep the base behaviour.
      super().__post_init__()
      return

    for transformer in transformers:
      if getattr(transformer, "_is_cached", False):
        raise ValueError(f"{transformer.__class__.__name__} already has cache wrappers installed, "
                         "so a probe would read the wrapper's contract instead of the block's. "
                         "Build the adapter before enabling cache.")

    deferred = (self.probe_fn is None and self.probe_inputs is None and not self.probe_now
                and not isinstance(self.pipe, FakeDiffusionPipeline))
    if deferred and self.cache_mode is None:
      # No normalization yet: an explicit v1 at enable_cache must not inherit a v2 surface. The
      # effective mode is resolved before the deferred probe and before parallelism is applied.
      self._deferred_transformers = transformers
      self._deferred_transformer = transformers[0]
      self.transformer = transformers[0] if len(transformers) == 1 else list(transformers)
      return

    # Eager probes, and deferred probes with an explicit mode, default auto cache to v2: the
    # per-block dispatcher keeps stock loop control flow instead of collapsing the block stack.
    self._set_cache_mode(normalize_cache_mode(self.cache_mode) or "v2", transformers)

    # The effective mode is known before probing; v2 observes stock block contracts. Apply the
    # registered v2 normalization recipe before any probe so the probe (and an eager transformer-
    # only build) observes the canonical surface instead of the stock loop.
    self.apply_patch_functor(self.cache_mode, transformers)
    self._prepare_deferred_v2_normalization(transformers)

    if self.probe_fn is None and self.probe_inputs is None and not self.probe_now:
      # Deferred probing wraps the pipeline's `__call__`. A transformer-only adapter has no
      # callable pipeline -- `maybe_fake_pipe` substitutes a `FakeDiffusionPipeline` placeholder
      # that nothing ever calls -- so the probe would never fire and the cache would silently never
      # be installed. Probe eagerly instead, which is all a transformer-only adapter can do.
      if isinstance(self.pipe, FakeDiffusionPipeline):
        logger.info("Transformer-only adapter: probing now, since there is no pipeline call to "
                    "defer the probe to.")
        self._auto_populate(transformers)
        self._finish_post_init()
        return
      # Deferred: the first inference carries the real transformer inputs, so no separate probe
      # run is needed. `enable_cache` routes this to `AutoCacheAdapter`, which probes and wires
      # the cache from inside that first call.
      self._deferred_transformers = transformers
      # The first denoiser stays as the pending-probe marker for `enable_cache` and Ray workers.
      self._deferred_transformer = transformers[0]
      # Backfill all denoisers so downstream parallelism and quantization dispatch reach every one.
      self.transformer = transformers[0] if len(transformers) == 1 else list(transformers)
      return

    self._auto_populate(transformers)
    self._finish_post_init()

  @classmethod
  def from_pipe(cls, pipe_or_transformer: Any, **kwargs: Any) -> "AutoBlockAdapter":
    """Build a deferred adapter from a pipeline or a bare transformer.

    This is what `enable_cache(..., auto=True)` uses: it bypasses the adapter registry, because
    the point is to adapt a model cache-dit has no registered adapter for.

    :param pipe_or_transformer: A pipeline, or a transformer module for transformer-only use.
    :param kwargs: Forwarded to `AutoBlockAdapter`, e.g. `exclude_blocks_names`.
    :returns: An adapter that probes on the first inference.
    """

    if isinstance(pipe_or_transformer,
                  torch.nn.Module) and not hasattr(pipe_or_transformer, "transformer"):
      reason = getattr(pipe_or_transformer, "_cache_dit_v2_unsupported_reason", None)
      obj = cls(transformer=pipe_or_transformer, **kwargs)
      if reason and kwargs.get("v2_unsupported_reason") is None:
        obj.v2_unsupported_reason = reason
      return obj
    reason = getattr(pipe_or_transformer, "_cache_dit_v2_unsupported_reason", None)
    if reason is None:
      reason = getattr(getattr(pipe_or_transformer, "transformer", None),
                       "_cache_dit_v2_unsupported_reason", None)
    obj = cls(pipe=pipe_or_transformer, **kwargs)
    if reason and kwargs.get("v2_unsupported_reason") is None:
      obj.v2_unsupported_reason = reason
    return obj

  @classmethod
  def from_legacy(cls, adapter: BlockAdapter, **kwargs: Any) -> "AutoBlockAdapter":
    """Rebuild a legacy `BlockAdapter(auto=True)` as a probing adapter.

    The legacy `auto` mode selected one stack by name prefix and required `forward_pattern` up
    front. Both are replaced by the probe, which discovers every stack and infers the pattern, so
    only the pipeline and transformer are carried over.

    :param adapter: The legacy adapter with `auto=True`.
    :param kwargs: Forwarded to `AutoBlockAdapter`, e.g. `exclude_blocks_names` or `probe_now`.
    :returns: An adapter that probes, eagerly when `probe_now=True`, otherwise on the first
      inference.
    """

    logger.warning("`BlockAdapter(auto=True)` now probes the transformer and infers the forward "
                   "pattern; the legacy prefix-based block selection is no longer used.")
    if adapter.forward_pattern is not None:
      logger.warning("The `forward_pattern` passed with `auto=True` is ignored: the probe infers "
                     "it from the observed block calls.")
    # Fields the probe cannot reproduce, so they are carried over rather than silently dropped.
    if adapter.blocks_policy != "max":
      logger.warning(f"`blocks_policy={adapter.blocks_policy}` is ignored: stack selection uses "
                     "`stacks_policy` or `include_blocks_names` / `exclude_blocks_names`.")
    requires_real_probe = kwargs.pop("requires_real_probe", adapter.requires_real_probe)
    obj = cls(
      pipe=adapter.pipe,
      transformer=adapter.transformer,
      patch_functor=adapter.patch_functor,
      params_modifiers=adapter.params_modifiers,
      dummy_blocks_names=adapter.dummy_blocks_names,
      has_separate_cfg=adapter.has_separate_cfg,
      requires_real_probe=requires_real_probe,
      v2_contract=adapter.v2_contract,
      v2_normalization=adapter.v2_normalization,
      v2_unsupported_reason=adapter.v2_unsupported_reason,
      required_cache_mode=adapter.required_cache_mode,
      **kwargs,
    )
    return obj

  def _finish_post_init(self) -> None:
    """Run the base post-init steps that follow block discovery."""

    # Block discovery and any v1 functor have already run.
    self.maybe_fill_attrs()
    self.maybe_skip_checks()
    # `maybe_skip_checks` re-enables the signature check for diffusers transformers, but the probe
    # already verified the real contract, so both checks stay off.
    for attr, requested in self._requested_checks.items():
      if requested:
        logger.warning(f"AutoBlockAdapter forces {attr}=False although it was set to True: the "
                       "probe already observed the real block contract, and the signature and "
                       "annotation checks would reject contracts it verified (a block may name "
                       "its parameter differently from the call site, and may annotate a tuple "
                       "while returning one tensor).")
    self.check_forward_pattern = False
    self.check_num_outputs = False

  def _resolve_transformers(self) -> List[torch.nn.Module]:
    """Every denoising transformer this adapter has to probe, in execution order.

    A pipeline may own a second denoiser (`transformer_2` / `unconditional_transformer`), as Wan
    2.2 does for its high-noise and low-noise stages. Probing only the primary one would cache
    half the model and say nothing about it, so all of them are returned.

    :returns: The transformers to probe, empty when there is nothing to probe yet.
    """

    if isinstance(self.transformer, list):
      return list(self.transformer)
    if self.transformer is not None:
      return [self.transformer]
    if isinstance(self.pipe, FakeDiffusionPipeline):
      transformer = self.pipe.transformer
      return [] if transformer is None else [transformer]
    modules = [module for _, module in iter_transformer_modules(self.pipe)]
    if len(modules) > 1:
      logger.info(f"{self.pipe.__class__.__name__} owns {len(modules)} denoising transformers; "
                  "the probe describes every one of them.")
    return modules

  def _auto_populate(self,
                     transformers: List[torch.nn.Module],
                     captured_inputs: Optional[Dict[str, Any]] = None) -> None:
    """Discover the block stacks and forward patterns of every transformer.

    :param transformers: Transformers to probe, in execution order.
    :param captured_inputs: Real `transformer.forward` kwargs captured from the first inference,
      reused across denoisers so a staged pipeline does not have to run past its boundary.
    """

    self.apply_patch_functor(self.cache_mode, transformers)
    self._prepare_deferred_v2_normalization(transformers)
    if self.probe_fn is not None and self.probe_inputs is not None:
      raise ValueError("Pass either `probe_fn` or `probe_inputs`, not both: `probe_fn` lets the "
                       "pipeline build the transformer inputs itself.")
    if self.probe_fn is not None:
      captured_inputs = _capture_transformer_inputs(transformers, self.probe_fn,
                                                    self.probe_generators)
    all_blocks: List[List[torch.nn.ModuleList]] = []
    all_blocks_name: List[List[str]] = []
    all_patterns: List[List[ForwardPattern]] = []
    all_observed_names: List[Set[str]] = []
    self._auto_stack_reports = []
    self._auto_v2_switch_inputs = {}
    path_by_id = {id(module): name for name, module in iter_transformer_modules(self.pipe)}
    multi_denoiser = len(transformers) > 1
    for index, transformer in enumerate(transformers):
      label = (path_by_id.get(id(transformer))
               or ("transformer" if index == 0 else f"transformer_{index}"))
      try:
        blocks, blocks_name, patterns, observed_names = self._probe_one(
          transformer, captured_inputs, transformer_label=label if multi_denoiser else None)
      except (ValueError, RuntimeError) as e:
        # Denoisers in a staged pipeline usually share a class, so name which half failed.
        if len(transformers) > 1:
          raise type(e)(f"denoiser {index + 1} of {len(transformers)} "
                        f"({transformer.__class__.__name__}): {e}") from e
        raise
      self._auto_v2_switch_inputs[index] = getattr(self, "_probe_switch_inputs", {})
      all_blocks.append(blocks)
      all_blocks_name.append(blocks_name)
      all_patterns.append(patterns)
      all_observed_names.append(observed_names)
    self._probe_observed_names = all_observed_names

    single = len(transformers) == 1
    self.transformer = transformers[0] if single else list(transformers)
    # Single denoiser keeps the flat layout; multiple denoisers use one stack list per transformer
    # so `BlockAdapter.normalize` reads them as already grouped.
    self.blocks = all_blocks[0] if single else all_blocks
    self.blocks_name = all_blocks_name[0] if single else all_blocks_name
    self.forward_pattern = all_patterns[0] if single else all_patterns
    # The probe observed the real contract, so neither signature- nor annotation-based check may
    # run afterwards: both would reject a contract the probe already verified (a block may name
    # its parameter differently from the call site, and may annotate a tuple while returning one
    # tensor).
    self.check_num_outputs = False
    self.check_forward_pattern = False
    if self.has_separate_cfg is False:
      self.has_separate_cfg = BlockAdapterRegister.has_separate_cfg(self.pipe)
    if normalize_cache_mode(self.cache_mode) == "v2":
      self._inherit_registry_contract(transformers)

  def _set_cache_mode(self, mode: str, transformers: List[torch.nn.Module]) -> None:
    """Check v1 compatibility before probing or installing a deferred pipeline wrapper."""
    if mode == "v1":
      from .model_adapters.common import _flux2_uses_kv_cache

      # Resolving an entire registered adapter here can install hooks on unrelated models.
      required = normalize_cache_mode(self.required_cache_mode)
      for transformer in transformers:
        if required == "v2" or _flux2_uses_kv_cache(transformer):
          raise ValueError(f"{type(transformer).__name__} requires cache mode 'v2', "
                           "but the requested cache mode is 'v1'.")
    self.cache_mode = mode

  def _prepare_deferred_v2_normalization(self, transformers: List[torch.nn.Module]) -> None:
    """Apply the registered v2 normalization recipe before probing or parallelism.

    Auto probing (eager or deferred) and a parallel planner must see the same normalized model
    surface the registered adapter declares. Applying the registered recipe here -- before the
    probe, parallelism plan or cache assembly -- keeps both entry points on one surface; the probe
    still validates the contract before adopting it.

    An explicit caller contract keeps its own fields, including any recipe or normalized surface it
    already carries. The registered surface is merged only when compatible; a conflict is fail-
    closed for models that require a normalized surface and otherwise keeps the caller's contract
    with a warning.

    :param transformers: Denoisers that are about to be probed or parallelized.
    """

    if normalize_cache_mode(self.cache_mode) != "v2":
      return
    if not transformers:
      return
    if getattr(self, "_v2_normalization_prepared", False):
      return
    if self.v2_normalization is not None:
      # A caller-supplied recipe wins over the registry; still apply it before probing/parallelism.
      from ...normalization.pipeline import apply_v2_normalization_recipe
      for transformer in transformers:
        if isinstance(transformer, torch.nn.Module):
          apply_v2_normalization_recipe(transformer, self.v2_contract, self.v2_normalization)
      self._v2_normalization_prepared = True
      return
    registered = getattr(self, "_pending_registered_adapter", None)
    if registered is None:
      axes = getattr(self, "_requested_parallel_axes", None)
      try:
        if axes is not None and requested_parallel_axes() is None:
          with publish_requested_parallel_axes(axes):
            registered = self._resolve_registered_adapter(transformers)
        else:
          registered = self._resolve_registered_adapter(transformers)
      except (AssertionError, AttributeError, ImportError, TypeError, KeyError, ValueError) as exc:
        logger.warning(f"auto=True could not read the registered adapter's v2 contract for "
                       f"{self.pipe.__class__.__name__} ({type(exc).__name__}: {exc}); keeping the "
                       "contract the probe inferred.")
        registered = None
      if registered is not None:
        self._pending_registered_adapter = registered
    if registered is None:
      return
    reason = getattr(registered, "v2_unsupported_reason", None)
    if reason and not getattr(self, "v2_unsupported_reason", None):
      self.v2_unsupported_reason = reason
    registered_contract = getattr(registered, "v2_contract", None)
    registered_recipe = getattr(registered, "v2_normalization", None)
    if registered_contract is None:
      return
    surface = getattr(registered_contract, "normalized_surface", None)
    has_surface = surface is not None and getattr(surface, "surface_id", "stock") != "stock"
    if registered_recipe is None:
      if has_surface:
        detail = f"registered surface '{surface.surface_id}' has no v2_normalization recipe"
        if getattr(registered, "v2_normalization_required", False):
          if not getattr(self, "v2_unsupported_reason", None):
            self.v2_unsupported_reason = (
              "cache v2 requires a registered normalized surface for this model, but " + detail +
              ".")
          logger.warning(f"auto=True cannot apply the registered normalized surface for "
                         f"{self.pipe.__class__.__name__}: {detail}; cache v2 will be rejected.")
        else:
          logger.warning(f"auto=True keeps the current v2 contract for "
                         f"{self.pipe.__class__.__name__} instead of the registered surface "
                         f"'{surface.surface_id}': {detail}.")
        self._pending_registered_adapter = None
        self._v2_registry_contract_skipped = True
        self._v2_normalization_prepared = True
      return
    if not has_surface:
      return
    current = self.v2_contract
    current_surface = getattr(current, "normalized_surface", None)
    has_explicit_surface = (current_surface is not None
                            and getattr(current_surface, "surface_id", "stock") != "stock")
    if has_explicit_surface:
      if current_surface != surface:
        self._handle_surface_conflict(
          registered,
          f"the explicit v2 contract declares normalized surface '{current_surface.surface_id}', "
          f"which conflicts with registered surface '{surface.surface_id}'")
        return
      candidate = current
    else:
      candidate = dataclasses.replace(current, normalized_surface=surface)
      from ...normalization.guards import NormalizationGuardError, validate_surface_compatibility
      try:
        validate_surface_compatibility(candidate)
      except NormalizationGuardError as exc:
        self._handle_surface_conflict(registered, str(exc))
        return
    self.v2_contract = candidate
    self.v2_normalization = registered_recipe
    from ...normalization.pipeline import apply_v2_normalization_recipe

    for transformer in transformers:
      if isinstance(transformer, torch.nn.Module):
        apply_v2_normalization_recipe(transformer, self.v2_contract, self.v2_normalization)
    self._v2_normalization_prepared = True

  def _handle_surface_conflict(self, registered, detail: str) -> None:
    """Fail closed or keep the explicit contract when the registered surface cannot be merged.

    :param registered: Registered adapter whose surface/recipe conflicts with the explicit contract.
    :param detail: Human-readable conflict description.
    """

    self._pending_registered_adapter = None
    self._v2_registry_contract_skipped = True
    self._v2_normalization_prepared = True
    detail = detail.rstrip(".")
    if getattr(registered, "v2_normalization_required", False):
      if not getattr(self, "v2_unsupported_reason", None):
        self.v2_unsupported_reason = (
          "cache v2 requires a registered normalized surface for this model, but " + detail + ".")
      logger.warning(f"auto=True cannot apply the registered normalized surface for "
                     f"{self.pipe.__class__.__name__}: {detail}; cache v2 will be rejected.")
      return
    logger.warning(f"auto=True keeps the explicit v2 contract for "
                   f"{self.pipe.__class__.__name__} instead of the registered normalized surface: "
                   f"{detail}.")

  def _inherit_registry_contract(self, transformers: List[torch.nn.Module]) -> None:
    """Adopt the registered `v2_contract` / `v2_normalization` when they match what the probe saw.

    `auto=True` deliberately bypasses the adapter registry, which drops the registered contract as
    well: a default `V2Contract()` leaves `force_compute_all`, `force_compute_inputs`,
    `readonly_names` and `allow_conditional_skips` empty, so v2 caches surfaces the registered
    adapter would compute in full. The contract is only adopted when its stream
    names agree with the block inputs the probe observed -- a registered `hidden_name="x"` or
    `encoder_name=None` describes a different loop than the one the probe just read, and adopting
    it would bind the wrong stream instead of failing.

    The registry's `patch_functor` is not carried over: v2 never applies it, and v1 would install a
    functor picked by class-name prefix onto a model the probe already described, irreversibly.

    :param transformers: The denoisers the probe described.
    :raises ValueError: When a registered contract contradicts the observed block inputs.
    """

    explicit = (self.v2_contract != _DEFAULT_V2_CONTRACT or self.v2_normalization is not None)
    if explicit:
      # The caller (or `from_legacy`, or `_prepare_deferred_v2_normalization`) already said what
      # contract to use; overwriting it would drop a field the caller asked for. Still validate
      # its stream names against the loop the probe observed, and drop any pending registered
      # adapter so a later axes re-read cannot resurrect a skipped surface.
      self._pending_registered_adapter = None
      self._validate_contract_streams(self.v2_contract, transformers, source="explicit v2 contract")
      logger.info(f"auto=True keeps the v2 contract passed to "
                  f"{self.__class__.__name__} and does not replace it with the registered one.")
      return

    if getattr(self, "_v2_registry_contract_skipped", False):
      self._pending_registered_adapter = None
      self._validate_contract_streams(self.v2_contract, transformers)
      return

    registered = getattr(self, "_pending_registered_adapter", None)
    if registered is not None:
      self._pending_registered_adapter = None
    else:
      axes = getattr(self, "_requested_parallel_axes", None)
      try:
        if axes is not None and requested_parallel_axes() is None:
          with publish_requested_parallel_axes(axes):
            registered = self._resolve_registered_adapter(transformers)
        else:
          registered = self._resolve_registered_adapter(transformers)
      except (AssertionError, AttributeError, ImportError, TypeError, KeyError, ValueError) as exc:
        # A factory may assert on a pipeline shape the probe did not expect. That is not a contract
        # conflict, so the default contract stays -- but say so rather than dropping it silently.
        logger.warning(f"auto=True could not read the registered adapter's v2 contract for "
                       f"{self.pipe.__class__.__name__} ({type(exc).__name__}: {exc}); keeping the "
                       "contract the probe inferred.")
        return

    if registered is None:
      return
    reason = getattr(registered, "v2_unsupported_reason", None)
    if reason and not getattr(self, "v2_unsupported_reason", None):
      self.v2_unsupported_reason = reason
    required_mode = normalize_cache_mode(getattr(registered, "required_cache_mode", None))
    if required_mode is not None and getattr(self, "required_cache_mode", None) is None:
      self.required_cache_mode = required_mode

    contract = getattr(registered, "v2_contract", None)
    if contract is None:
      return

    self._validate_contract_streams(contract, transformers)

    inherited = [
      name for name in _V2_CONTRACT_FIELDS
      if getattr(contract, name) != getattr(_DEFAULT_V2_CONTRACT, name)
    ]
    surface_declared = getattr(contract, "normalized_surface", None)
    has_surface = surface_declared is not None and surface_declared.surface_id != "stock"
    if not inherited and not has_surface and registered.v2_normalization is None:
      return

    self.v2_contract = contract
    if self.v2_normalization is None:
      self.v2_normalization = registered.v2_normalization
    label = ', '.join(inherited)
    if not label and has_surface:
      label = f"normalized_surface='{surface_declared.surface_id}'"
    logger.info(f"auto=True inherited the registered v2 contract for "
                f"{self.pipe.__class__.__name__}: {label or 'defaults'}.")

  def _validate_contract_streams(self,
                                 contract,
                                 transformers: List[torch.nn.Module],
                                 source: str = "registered adapter") -> None:
    """Check a v2 contract's stream names against the block inputs the probe observed.

    :param contract: Effective v2 contract (explicit, merged or registered).
    :param transformers: Denoisers the probe described.
    :raises ValueError: When a declared stream name contradicts the observed block inputs.
    """

    surface = getattr(contract, "normalized_surface", None)
    if surface is not None and surface.surface_id != "stock":
      # A normalized surface overrides the stock names at run time (`BlockContract`), so comparing
      # the stock fields would let a surface that renames a stream pass the check unnoticed.
      declared_hidden = surface.hidden_name
      declared_encoder = surface.encoder_name
    else:
      declared_hidden = contract.hidden_name
      declared_encoder = contract.encoder_name

    observed_by_transformer = getattr(self, "_probe_observed_names", None) or []
    conflicts = []
    all_patterns = self.forward_pattern
    for index, (transformer, stacks) in enumerate(
        zip(transformers, self.blocks if len(transformers) > 1 else [self.blocks])):
      patterns = all_patterns if len(transformers) == 1 else all_patterns[index]
      if not isinstance(patterns, (list, tuple)):
        patterns = (patterns, )
      observed = set()
      for blocks in stacks:
        observed |= _block_input_names(blocks[0])
      if index < len(observed_by_transformer):
        observed |= observed_by_transformer[index]
      hidden_only = bool(patterns) and all(
        getattr(pattern, "Forward_H_only", False) for pattern in patterns)
      if not observed:
        default_names = (declared_hidden == HIDDEN_STATES_KEY
                         and declared_encoder in (None, ENCODER_STATES_KEY))
        if not default_names:
          raise ValueError(
            f"The v2 contract for {self.pipe.__class__.__name__} declares stream names "
            f"hidden_name='{declared_hidden}', encoder_name={declared_encoder!r}, but the block "
            "signatures could not be read to verify them. Set the block adapter manually.")
        logger.warning(f"auto=True could not read block signatures for "
                       f"{transformer.__class__.__name__}; skipping the v2 contract stream checks "
                       f"for {self.pipe.__class__.__name__}.")
        continue
      if declared_hidden not in observed:
        conflicts.append(f"{transformer.__class__.__name__}: hidden_name="
                         f"'{declared_hidden}' is not a block input (observed: "
                         f"{sorted(observed)})")
      # A hidden-only loop never reads `encoder_name` (`BlockContract.bind` ignores it when the
      # observed pattern is `Forward_H_only`), so the default contract's encoder name must not be
      # treated as a conflict for e.g., Qwen-Image 2.1, whose blocks take only `hidden_states`.
      if declared_encoder is None:
        if not hidden_only:
          conflicts.append(f"{transformer.__class__.__name__}: encoder_name=None contradicts the "
                           f"observed two-stream loop (observed: {sorted(observed)})")
      elif declared_encoder not in observed and not hidden_only:
        conflicts.append(f"{transformer.__class__.__name__}: encoder_name="
                         f"'{declared_encoder}' is not a block input (observed: "
                         f"{sorted(observed)})")
    if conflicts:
      if source == "registered adapter":
        raise ValueError(
          f"The registered adapter for {self.pipe.__class__.__name__} declares a v2 contract that "
          f"contradicts what the auto probe observed: {'; '.join(conflicts)}. A registered contract "
          "describes the loop the adapter was written for; adopting it for a different one would "
          "bind the wrong stream. Drop `auto=True` to use the registered adapter.")
      raise ValueError(
        f"The explicit v2 contract for {self.pipe.__class__.__name__} contradicts what the auto "
        f"probe observed: {'; '.join(conflicts)}. Set the block adapter or v2_contract manually.")

  def _resolve_registered_adapter(self, transformers: List[torch.nn.Module]):
    """Look the registry up by pipeline first, then by denoiser class.

    A custom pipeline name need not carry a registered prefix: the normalized surface belongs to
    the transformer family. Heterogeneous multi-denoiser pipelines do not fall back to one family
    contract because their denoisers may require different surfaces.

    :param transformers: The denoisers the probe described.
    :returns: The registered adapter, or None when no unambiguous family matches.
    """

    registered = None
    if isinstance(self.pipe, FakeDiffusionPipeline) or is_pipeline(self.pipe):
      registered = BlockAdapterRegister.get_adapter(self.pipe, skip_post_init=True)
    if registered is not None:
      return registered
    if not transformers:
      return None
    first = transformers[0]
    if any(transformer.__class__ is not first.__class__ for transformer in transformers[1:]):
      logger.warning("auto=True cannot inherit one registered v2 contract for heterogeneous "
                     "multi-denoiser pipeline "
                     f"{self.pipe.__class__.__name__}; keeping the contract the probe inferred.")
      return None
    return BlockAdapterRegister.get_adapter(first, skip_post_init=True)

  def _normalized_surface_for_probe(self):
    """Active normalized surface the probe should read stream names from, if any."""

    if normalize_cache_mode(self.cache_mode) != "v2":
      return None
    surface = getattr(self.v2_contract, "normalized_surface", None)
    if surface is not None and getattr(surface, "surface_id", "stock") != "stock":
      return surface
    return None

  def _probe_one(
    self,
    transformer: torch.nn.Module,
    captured_inputs: Optional[Dict[str, Any]] = None,
    *,
    transformer_label: Optional[str] = None,
  ) -> Tuple[List[torch.nn.ModuleList], List[str], List[ForwardPattern], Set[str]]:
    """Discover the block stacks, forward patterns and observed input names of one transformer."""
    self._probe_switch_inputs = {}

    surface = self._normalized_surface_for_probe()
    if surface is not None:
      hidden_name = surface.hidden_name
      encoder_name = surface.encoder_name
    elif normalize_cache_mode(self.cache_mode) == "v2":
      contract = self.v2_contract
      hidden_name = getattr(contract, "hidden_name", HIDDEN_STATES_KEY)
      encoder_name = getattr(contract, "encoder_name", ENCODER_STATES_KEY)
    else:
      hidden_name = HIDDEN_STATES_KEY
      encoder_name = ENCODER_STATES_KEY
    stacks, rejected = _collect_stacks(transformer, hidden_name)
    if rejected:
      # A real DiT builds one `to_out` ModuleList per attention layer, so listing every rejected
      # name would print kilobytes on each construction. Group by reason and show a sample.
      by_reason: Dict[str, List[str]] = {}
      for name, reason in rejected.items():
        by_reason.setdefault(reason, []).append(name)
      summary = "; ".join(f"{reason}: {len(names)} ({', '.join(sorted(names)[:3])}"
                          f"{', ...' if len(names) > 3 else ''})"
                          for reason, names in by_reason.items())
      logger.info(f"{transformer.__class__.__name__} holds ModuleList(s) that are not block stacks "
                  f"and are left uncached -- {summary}.")
    if not stacks:
      reasons = "; ".join(f"{name}: {reason}" for name, reason in rejected.items()) or "none found"
      raise ValueError(f"No repeated block stack found on {transformer.__class__.__name__} "
                       f"(rejected: {reasons}). cache-dit block patterns need a block forward "
                       f"with a '{hidden_name}' parameter; if this model names it "
                       "differently, set the block adapter manually.")

    selected = self._select_stacks(stacks,
                                   rejected,
                                   transformer,
                                   transformer_label=transformer_label)
    if not selected:
      if (normalize_cache_mode(self.cache_mode) == "v2" and self.include_blocks_names is None
          and self.exclude_blocks_names is None
          and all(len(stack.blocks) == 1 for stack in stacks)):
        raise ValueError(
          f"AutoBlockAdapter found only zero-savings one-block stack(s) on "
          f"{transformer.__class__.__name__}: {[stack.name for stack in stacks]}. Cache v2 "
          "requires at least one skippable block; disable caching for this transformer or use a "
          "manual adapter with a stack containing at least two blocks.")
      raise ValueError(f"No block stack left after filtering on {transformer.__class__.__name__} "
                       f"(include={self.include_blocks_names}, "
                       f"exclude={self.exclude_blocks_names}); set the block adapter manually.")

    probe_inputs = self._resolve_probe_inputs(transformer, captured_inputs)
    block_fqns = [fqn for stack in selected for fqn in stack.block_fqns]
    # Generators are preserved around the probe forward only when the caller opted in through
    # `probe_generators`: with the default `None`, every path keeps the pre-`probe_generators`
    # behavior, including a `probe_inputs` container that carries a generator a block may draw
    # from. When the caller opted in, generators found in the resolved probe inputs join the
    # snapshot set; `preserve_generator_states` deduplicates by identity.
    probe_generators = None
    if self.probe_generators is not None:
      probe_generators = [*self.probe_generators, *_explicit_generators((), probe_inputs)]
    with preserve_generator_states(probe_generators):
      probe = probe_transformer(transformer,
                                probe_inputs,
                                block_fqns,
                                fake=self._probe_fake_for(transformer, probe_inputs))

    blocks: List[torch.nn.ModuleList] = []
    blocks_name: List[str] = []
    patterns: List[ForwardPattern] = []
    observed_names: Set[str] = set()
    skipped: List[str] = []
    branch_names: set = set()
    switch_inputs: Dict[str, Tuple[str, ...]] = {}
    for stack in selected:
      calls = _calls_for_stack(probe, stack)
      if calls is None:
        skipped.append(stack.name)
        continue
      observed_names |= _probe_call_input_names(calls)
      # These two gates belong to cache v1 only. V1 replaces the ModuleList with a one-element
      # wrapper, so the upstream loop runs once and extra loop-body statements, per-layer values
      # or accumulated state would be lost -- reject them instead of caching a wrong surface.
      # Cache v2 wraps each block call in place and leaves transformer.forward and the loop
      # untouched, so all loop-body work still executes and must not reject the stack. Pattern
      # inference below still verifies the per-block I/O contract (an evolving hidden stream
      # rewritten between blocks stays ambiguous and is rejected in both modes).
      if normalize_cache_mode(self.cache_mode) != "v2":
        _check_loop_body_invariants(calls, stack.name)
        branch_names |= _check_loop_body_source(transformer, stack.name)
      else:
        # v2 keeps the loop, so only the accumulation whose result is consumed afterwards is
        # unsafe: a skipped block replays one reconstructed tensor into every slot of the
        # collection, and the block inputs keep their identity, so no runtime guard sees it.
        stream_names = tuple(name for name in (hidden_name, encoder_name) if name is not None)
        v2_read_names = _check_v2_loop_body_accumulation(transformer, stack.name, stream_names)
        # Optional arguments left off during probing but read per layer inside the loop can
        # still change what a skipped block would have computed (e.g. `block(h, kv=kv_cache[i])`
        # when `kv_cache` was None at probe time). Watch them and force a single full-compute
        # pass at runtime instead of rejecting the stack.
        watched, _ = self._resolve_watched_parameters(transformer, probe_inputs, v2_read_names)
        if watched:
          switch_inputs[stack.name] = tuple(watched)
      pattern = _infer_pattern(calls, stack.name, hidden_name, encoder_name)
      logger.info(f"Auto selected stack '{stack.name}': {stack.blocks[0].__class__.__name__} "
                  f"x{len(stack.blocks)}, pattern {pattern}, "
                  f"in={sorted(_tensor_inputs(calls[0]))}, out={calls[0].output_kinds}.")
      blocks.append(stack.blocks)
      blocks_name.append(stack.name)
      patterns.append(pattern)

    # A selected stack that the probe could not describe would silently leave part of the model
    # uncached, so it is reported instead. Exclude it explicitly if that is what you want.
    if skipped:
      raise ValueError(
        f"Probing {transformer.__class__.__name__} could not describe stack(s) {skipped}: the "
        "probe did not call each of their blocks exactly once, consecutively and in container "
        "order. Pass `probe_inputs`/`probe_fn` that exercise them, add them to "
        "`exclude_blocks_names` (Python), use CLI `exclude_blocks_names=stack.a+stack.b`, use "
        "`stacks_policy=\"longest\"` to cache only the longest stack instead, or set the block "
        "adapter manually.")

    # Installed only once the adapter is known to be usable: a hook left behind by a failed probe
    # would refuse every later forward of a transformer that is not cached at all. The raising
    # forward pre-hook guard stays v1-only; v2 handles probed-off optional per-layer arguments
    # per pass through `BlockCoordinator`'s `auto_switch_inputs` force-compute path.
    spec = (None if normalize_cache_mode(self.cache_mode) == "v2" else self._resolve_probe_guard(
      transformer, probe_inputs, branch_names))
    self._remember_probe_guard(transformer, spec)
    if spec is not None:
      self._install_probe_guard(transformer, spec[0], spec[1])
    self._probe_switch_inputs = switch_inputs

    return blocks, blocks_name, patterns, observed_names

  def _resolve_probe_guard(
    self,
    transformer: torch.nn.Module,
    probe_inputs: Dict[str, Any],
    read_names: Set[str],
  ) -> Optional[Tuple[List[str], List[str]]]:
    """Decide which parameters a v1 guard has to watch, while `forward` is still the original one.

    The probe runs once, so a per-layer value the loop derives from an argument it left at its
    default -- SD3's `is_skip = index_block in skip_layers`, FLUX.2's `kv_attn_kwargs['kv_cache']`,
    Qwen-Image-2.1's `layer_cache`, LTX-2's STG mask -- leaves no trace at install time and would
    be frozen at the first block's value once the wrapper collapses the loop. Watching those names
    and refusing the forward that switches one on turns a silently wrong image into a message that
    names the argument.

    An argument counts as switched on only when it actually carries something: an empty container,
    `False` and `None` leave the branch off, so a pipeline that hands `joint_attention_kwargs={}` to
    every forward is not refused.

    The names are settled here, not at install time: the cache replaces `transformer.forward`, and
    re-deriving them afterwards would read the wrapper instead of the model.

    :param transformer: Transformer the guard belongs to.
    :param probe_inputs: Inputs the probe ran with.
    :param read_names: Names the block loops read per layer.
    :returns: `(watched, positional)`, or `None` when no guard is warranted.
    """

    # A PatchFunctor has already moved the per-layer work into the block, so the loop this guard
    # would watch no longer runs as written; refusing a forward on its behalf would undo the functor.
    if getattr(transformer, "_is_patched", False):
      return None
    watched, positional = self._resolve_watched_parameters(transformer, probe_inputs, read_names)
    if not watched:
      return None
    return watched, positional

  def _resolve_watched_parameters(
    self,
    transformer: torch.nn.Module,
    probe_inputs: Dict[str, Any],
    read_names: Set[str],
  ) -> Tuple[List[str], List[str]]:
    """Map loop per-layer read names to forward parameters left off during probing.

    :param transformer: Transformer whose `forward` signature and aliases are inspected.
    :param probe_inputs: Inputs used during the probe.
    :param read_names: Names read per layer inside the block loops.
    :returns: `(watched, positional)` parameter lists; `watched` is empty when none qualify.
    """
    if not read_names:
      return [], []
    try:
      signature = inspect.signature(transformer.forward)
    except (TypeError, ValueError):
      return [], []

    positional = [
      name for name, param in signature.parameters.items()
      if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    ]
    # A loop may read a local the forward built from a parameter, as Cosmos does with
    # `controlnet_block_index_map`; one level of aliasing is what makes the parameter watchable.
    aliases = _parameter_aliases(transformer)
    watched = []
    for read_name in sorted(read_names):
      # A read name that is already a parameter is watched as itself; only a local is aliased.
      name = (read_name if read_name in signature.parameters else aliases.get(read_name, read_name))
      param = signature.parameters.get(name)
      # A variadic parameter absorbs whatever the caller passes, so it can not be judged by name.
      if param is None or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
        continue
      probe_value = probe_inputs.get(name,
                                     param.default if param.default is not param.empty else None)
      if not _switched_on(probe_value) and name not in watched:
        watched.append(name)
    return watched, positional

  def _install_probe_guard(
    self,
    transformer: torch.nn.Module,
    watched: List[str],
    positional: List[str],
  ) -> None:
    """Register the hook that refuses a forward switching one of `watched` on.

    :param transformer: Transformer the guard is installed on.
    :param watched: Parameter names the probe left off, settled by `_resolve_probe_guard`.
    :param positional: Positional parameter names of the original forward, in order.
    """

    def _pre_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
      bound = dict(zip(positional, args))
      bound.update(kwargs)
      for name in watched:
        if name in bound and _switched_on(bound[name]):
          raise RuntimeError(
            f"AutoBlockAdapter probed {transformer.__class__.__name__} without '{name}', but this "
            "forward switches it on. A block loop derives per-layer values from it, so caching "
            "would hand every block the first block's value. Pass `probe_inputs` that exercise it, "
            "or set the block adapter manually.")

    for handle in getattr(transformer, "_cache_dit_probe_guards", []):
      handle.remove()
    handle = transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    # Kept on the transformer, so releasing the cache hooks can take the guard with them.
    transformer._cache_dit_probe_guards = [handle]
    logger.info(f"Probe guard installed on {transformer.__class__.__name__} for {watched}.")

  def _remember_probe_guard(
    self,
    transformer: torch.nn.Module,
    spec: Optional[Tuple[List[str], List[str]]],
  ) -> None:
    """Keep what a guard watches, so a released cache can install it again.

    :param transformer: Transformer the guard belongs to.
    :param spec: `(watched, positional)` from `_resolve_probe_guard`, or `None`.
    """

    specs = getattr(self, "_probe_guard_specs", None)
    if specs is None:
      specs = self._probe_guard_specs = []
    specs[:] = [entry for entry in specs if entry[0] is not transformer]
    if spec is not None:
      specs.append((transformer, spec[0], spec[1]))

  def reinstall_probe_guards(self) -> None:
    """Install the guards again after the cache hooks released them.

    Releasing the cache takes the guard with it, because the loop runs every layer again; enabling
    the cache on the same adapter must bring it back, or a per-layer switch the probe never saw
    would freeze silently. The names were settled while the forward was still the model's own, so
    replaying them does not depend on what the cache wrapper replaced it with.
    """

    for transformer, watched, positional in list(getattr(self, "_probe_guard_specs", [])):
      self._install_probe_guard(transformer, watched, positional)

  def _select_stacks(self,
                     stacks: List[BlockStack],
                     rejected: Dict[str, str],
                     transformer: torch.nn.Module,
                     *,
                     transformer_label: Optional[str] = None) -> List[BlockStack]:
    """Choose which discovered stacks to cache.

    Explicit `include` / `exclude_blocks_names` win. Under `all`, the size guard drops stacks
    shorter than `min_stack_blocks` from a multi-stack transformer, as long as at least one stack
    reaches the threshold: a short auxiliary stack (MiniMax-H3's two-block `token_refiner`, which
    carries no AdaLN parameters and only processes the text stream) adds noise to the residual
    statistics instead of paying for itself, and a one-block stack can never hit. Models whose
    stacks are all below the threshold skip the guard entirely, so small models stay cacheable.
    `all` then caches every eligible stack; `longest` caches only the longest remaining stack after
    the v2 zero-savings filter (`max` keeps the first stack on a tie, so the choice is stable).

    :param stacks: Candidate stacks that passed discovery.
    :param transformer: Denoiser that owns the candidate stacks.
    :param rejected: Stacks discovery rejected, keyed by name with the reason. Naming one of them is
        allowed so a caller can acknowledge a list that is deliberately left uncached.
    :param transformer_label: Optional denoiser attribute label added to report entries when set.
    :returns: The stacks to cache.
    """

    known = {stack.name for stack in stacks} | set(rejected)
    is_v2 = normalize_cache_mode(self.cache_mode) == "v2"
    # Only filter by budget when `enable_cache` explicitly published one (and no per-context
    # `Fn`/`Bn` modifier overrode it). Unknown budget never filters, preserving pre-probed
    # `AutoBlockAdapter` selection semantics; merged per-stack configs are validated before
    # v2 installation as the backstop.
    budget = getattr(self, "_auto_stack_budget", None) if is_v2 else None

    def _budget_bad(stack: BlockStack) -> bool:
      fn, bn = budget
      return fn < 1 or bn < 0 or fn + bn >= len(stack.blocks)

    def _budget_detail(stack: BlockStack) -> str:
      fn, bn = budget
      return f"{stack.name} (N={len(stack.blocks)}, max Fn for Fn + Bn < N is {len(stack.blocks) - bn - 1})"

    def _unknown(names: List[str], arg: str) -> None:
      unknown = set(names) - known
      if unknown:
        raise ValueError(f"{arg} names unknown stack(s) {sorted(unknown)}; discovered stacks: "
                         f"{[stack.name for stack in stacks]}, rejected: {sorted(rejected)}.")

    skipped: Dict[str, str] = {}
    if self.include_blocks_names is not None:
      _unknown(self.include_blocks_names, "include_blocks_names")
      wanted = set(self.include_blocks_names)
      selected = [stack for stack in stacks if stack.name in wanted]
      skipped.update({
        stack.name: "not selected by include_blocks_names"
        for stack in stacks if stack.name not in wanted
      })
      if budget is not None:
        bad = [stack for stack in selected if _budget_bad(stack)]
        if bad:
          fn, bn = budget
          raise ValueError(
            f"Explicit include_blocks_names stack(s) {[s.name for s in bad]} cannot be cached "
            f"under the configured Fn={fn}, Bn={bn}: " + "; ".join(_budget_detail(s) for s in bad) +
            "; require Fn >= 1, Bn >= 0 and Fn + Bn < N so at least one block can be skipped. "
            "Adjust Fn_compute_blocks / Bn_compute_blocks explicitly (auto does not modify them) "
            "or include a stack that satisfies the budget.")
    else:
      if self.exclude_blocks_names is not None:
        _unknown(self.exclude_blocks_names, "exclude_blocks_names")
        excluded = set(self.exclude_blocks_names)
        eligible = [stack for stack in stacks if stack.name not in excluded]
        skipped.update({
          stack.name: "excluded by exclude_blocks_names"
          for stack in stacks if stack.name in excluded
        })
      else:
        eligible = list(stacks)

      if self.stacks_policy not in ("longest", "all"):
        raise ValueError(f"stacks_policy must be 'longest' or 'all', got {self.stacks_policy!r}.")

      if is_v2:
        for stack in eligible:
          if len(stack.blocks) == 1:
            skipped[stack.name] = "one block leaves no skippable block under cache v2"
        eligible = [stack for stack in eligible if len(stack.blocks) > 1]

      if budget is not None and eligible:
        bad = [stack for stack in eligible if _budget_bad(stack)]
        good = [stack for stack in eligible if not _budget_bad(stack)]
        if bad:
          fn, bn = budget
          detail = "; ".join(_budget_detail(s) for s in bad)
          for s in bad:
            skipped[s.name] = (
              f"Fn={fn}, Bn={bn} budget cannot skip any block in N={len(s.blocks)} "
              "(requires Fn >= 1, Bn >= 0 and Fn + Bn < N)")
          if not good:
            raise ValueError(
              f"No discovered block stack on {transformer.__class__.__name__} can be skipped "
              f"under cache v2 budget Fn={fn}, Bn={bn} (candidate details: {detail}; require "
              "Fn >= 1, Bn >= 0 and Fn + Bn < N so at least one block can be skipped). Auto does "
              "not modify Fn_compute_blocks automatically: choose explicit Fn_compute_blocks / "
              "Bn_compute_blocks satisfying Fn >= 1, Bn >= 0 and Fn + Bn < N (Python DBCacheConfig "
              "default Fn is 8 while CLI default Fn is 1), or choose stacks via "
              "include_blocks_names/exclude_blocks_names.")
          logger.warning(
            f"Auto stack selection skipped block stack(s) {[s.name for s in bad]} because the "
            f"configured Fn={fn}, Bn={bn} budget leaves no skippable block in them (details: "
            f"{detail}); caching continues on {[s.name for s in good]}. Python DBCacheConfig "
            "defaults to Fn=8 while the CLI defaults to Fn=1; set a smaller explicit "
            "Fn_compute_blocks or adjust include_blocks_names/exclude_blocks_names to change "
            "stack selection. The configured Fn is left unchanged.")
        eligible = good

      if self.stacks_policy == "all" and len(eligible) > 1 and self.min_stack_blocks > 0:
        big = [stack for stack in eligible if len(stack.blocks) >= self.min_stack_blocks]
        if big:
          short = [
            f"{stack.name} ({len(stack.blocks)} blocks)" for stack in eligible
            if len(stack.blocks) < self.min_stack_blocks
          ]
          if short:
            logger.info(f"Skipping short block stack(s) {short}: fewer than "
                        f"min_stack_blocks={self.min_stack_blocks} blocks, so caching them would "
                        "add noise to the residual statistics. Pass `include_blocks_names` to "
                        "cache one anyway, or `min_stack_blocks=0` to disable this guard.")
          skipped.update({
            stack.name: f"fewer than min_stack_blocks={self.min_stack_blocks}"
            for stack in eligible if len(stack.blocks) < self.min_stack_blocks
          })
          eligible = big

      if self.stacks_policy == "longest" and len(eligible) > 1:
        longest = max(eligible, key=lambda stack: len(stack.blocks))
        logger.info(
          "Multiple block stacks discovered; caching only the longest one "
          f"('{longest.name}', {len(longest.blocks)} blocks). The others "
          f"({[stack.name for stack in eligible if stack is not longest]}) are left uncached; "
          "pass `stacks_policy='all'` (plus `min_stack_blocks=0` to retain short stacks) or "
          "`include_blocks_names` to cache more than one.")
        skipped.update({
          stack.name: "not the longest stack under stacks_policy=longest"
          for stack in eligible if stack is not longest
        })
        eligible = [longest]
      selected = eligible

    if budget is not None and selected:
      fn, bn = budget
      low = [f"{s.name} (N={len(s.blocks)})" for s in selected if len(s.blocks) - fn - bn <= 1]
      if low:
        logger.warning(
          f"Low cache v2 skip budget on stack(s) {low} with Fn={fn}, Bn={bn}: at most 1 block can "
          "be skipped per cache hit, so cache benefit is limited. Consider a smaller explicit "
          "Fn_compute_blocks for larger skip intervals (Python default Fn=8, CLI default Fn=1).")

    extra_report_fields = ({
      "transformer_path": transformer_label
    } if transformer_label is not None else {})
    selected_names = {stack.name for stack in selected}
    selection_report = {
      "cached": [{
        "name": stack.name,
        "blocks": len(stack.blocks),
        **extra_report_fields,
      } for stack in selected],
      "skipped": [{
        "name": stack.name,
        "blocks": len(stack.blocks),
        "reason": skipped.get(stack.name, "not selected"),
        **extra_report_fields,
      } for stack in stacks if stack.name not in selected_names],
      "rejected": [{
        "name": name,
        "reason": reason,
        **extra_report_fields,
      } for name, reason in sorted(rejected.items())],
    }
    self._auto_stack_reports.append((transformer.__class__.__name__, selection_report))
    self._auto_stack_report = {
      kind: [
        dict(item, transformer=transformer_name)
        for transformer_name, report in self._auto_stack_reports for item in report[kind]
      ]
      for kind in ("cached", "skipped", "rejected")
    }
    return selected

  def _probe_fake_for(self, transformer: torch.nn.Module, probe_inputs: Dict[str, Any]) -> bool:
    """Decide whether the probe can run under FakeTensorMode.

    An offloaded transformer keeps its weights on the meta device, parks them behind layerwise or
    accelerator offload hooks, or installs AdaLN plan caching; fake activations on the real
    execution device cannot mix with those transfers or CPU-side plans. A real-tensor probe is the
    only option there: the offload hooks stream each block's weights in as it executes. This is
    automatic so leaving `probe_fake` at its default still works under layerwise offload, diffusers
    CPU offload and AdaLN plan caching.

    :param transformer: Transformer about to be probed.
    :param probe_inputs: Inputs the probe will run with.
    :returns: Whether the probe may use fake tensors.
    """

    if not self.probe_fake:
      return False
    if has_quantized_modules(transformer):
      logger.info(
        f"{transformer.__class__.__name__} contains quantized linear layers; auto probe runs "
        "with real tensors instead of FakeTensorMode.")
      return False
    if (self.requires_real_probe or BlockAdapterRegister.requires_real_probe_for(transformer)
        or BlockAdapterRegister.requires_real_probe_for(self.pipe)):
      logger.info(
        f"{transformer.__class__.__name__} requires a real-tensor probe (its forward derives a "
        "shape from tensor values), so the auto probe runs with real tensors instead of "
        "FakeTensorMode.")
      return False
    if (getattr(transformer, "_parallelism_config", None) is not None
        or getattr(transformer, "_cache_dit_tp_runtime", None) is not None):
      logger.info(
        f"{transformer.__class__.__name__} is parallelized, so the auto probe runs with real "
        "tensors instead of FakeTensorMode.")
      return False
    meta_params = [
      name for name, param in transformer.named_parameters() if param.device.type == "meta"
    ]
    if meta_params:
      logger.warning(
        f"{transformer.__class__.__name__} has {len(meta_params)} parameter(s) on the "
        "meta device (layerwise offload), so the probe runs with real tensors instead of "
        "fake ones: fake activations cannot mix with meta weights.")
      return False
    from ...offload.layerwise import _find_offload_related_hf_hook, get_layerwise_offload_handles

    for module in transformer.modules():
      if get_layerwise_offload_handles(module):
        logger.info(
          f"{transformer.__class__.__name__} is under cache-dit layerwise offload, so the auto "
          "probe runs with real tensors instead of FakeTensorMode.")
        return False
      if getattr(module, "_adaln_plan_ctx", None) is not None:
        logger.info(
          f"{transformer.__class__.__name__} has AdaLN plan caching installed, so the auto probe "
          "runs with real tensors instead of FakeTensorMode.")
        return False
    if _find_offload_related_hf_hook(transformer) is not None:
      logger.info(
        f"{transformer.__class__.__name__} carries accelerator offload hooks, so the auto probe "
        "runs with real tensors instead of FakeTensorMode.")
      return False
    return True

  def _resolve_probe_inputs(
    self,
    transformer: torch.nn.Module,
    captured_inputs: Optional[Dict[str, Any]] = None,
  ) -> Dict[str, Any]:
    """Decide which inputs one transformer's probe forward runs with."""

    if self.probe_fn is not None:
      # Already captured once in `_auto_populate` so every denoiser reuses it.
      return captured_inputs if captured_inputs is not None else {}
    if callable(self.probe_inputs):
      # The callable may sample tensors, so it runs under the same forked RNG as the probe. An
      # explicit generator is not covered by `fork_rng_for`, so its state is snapshotted and
      # restored around the callable; `None` keeps the legacy behavior of leaving it advanced.
      with fork_rng_for(transformer, all_devices=True):
        with preserve_generator_states(self.probe_generators):
          return self.probe_inputs()
    if isinstance(self.probe_inputs, dict):
      return self.probe_inputs
    if captured_inputs is not None:
      return captured_inputs
    return _synthesize_probe_inputs(transformer)
