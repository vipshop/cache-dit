"""Small ComfyUI HTTP surface for runtime status and explicit unload."""

from __future__ import annotations

from .runtime import RUNTIMES

_REGISTERED = False


def register_routes() -> None:
  """Attach status/unload routes when ComfyUI's PromptServer is available."""

  global _REGISTERED
  if _REGISTERED:
    return
  try:
    from aiohttp import web
    from server import PromptServer
  except Exception:
    return
  routes = getattr(PromptServer.instance, "routes", None)
  if routes is None:
    return

  @routes.get("/cache-dit/status")
  async def cache_dit_status(_request):
    return web.json_response(RUNTIMES.status())

  @routes.post("/cache-dit/unload")
  async def cache_dit_unload(request):
    payload = {}
    try:
      payload = await request.json()
    except Exception:
      pass
    node_id = payload.get("node_id") if isinstance(payload, dict) else None
    return web.json_response({"unloaded": RUNTIMES.unload(node_id)})

  async def cache_dit_cleanup(_app):
    RUNTIMES.unload()

  try:
    PromptServer.instance.app.on_cleanup.append(cache_dit_cleanup)
  except Exception:
    pass
  _REGISTERED = True
