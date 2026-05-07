from fastapi import FastAPI
from app.api.endpoints import router
from app.config.settings import settings
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title=settings.app_name, version="1.0.0")

# CORS for frontend if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

# Serve the static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(static_dir, "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=settings.debug)
