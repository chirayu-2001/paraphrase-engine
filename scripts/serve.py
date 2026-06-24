"""
Start the FastAPI paraphrase server.

Usage:
    python scripts/serve.py
    python scripts/serve.py --port 9000
    python scripts/serve.py --reload  # development mode with auto-reload

Once running, visit http://localhost:8000/docs for the interactive API docs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    parser = argparse.ArgumentParser(description="Start the paraphrase API server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    return parser.parse_args()


def main():
    args = parse_args()
    import uvicorn
    uvicorn.run(
        "src.api.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
