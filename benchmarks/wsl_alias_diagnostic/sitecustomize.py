"""Load the opt-in asynchronous Native KV address experiment."""

import os

if os.environ.get("KV_WSL_ASYNC_ALIAS") == "1":
    try:
        from async_alias import install

        install()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
elif os.environ.get("KV_WSL_SYNC_ALIAS") == "1":
    import synchronized_alias
