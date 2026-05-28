from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File

from pathlib import Path
import shutil
import zipfile

from src.inference.predictor import (
    run_inference,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")

UPLOAD_DIR.mkdir(exist_ok=True)


@app.get("/")
def home():

    return {
        "message": "Brain Tumor Segmentation API Running"
    }


@app.get("/predict")
def predict():

    return {
        "status": "API Working"
    }


@app.post("/predict")
async def predict_zip(
    file: UploadFile = File(...)
):

    zip_path = (
        UPLOAD_DIR / file.filename
    )

    with open(zip_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer,
        )

    extract_path = (
        UPLOAD_DIR /
        file.filename.replace(".zip", "")
    )

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as zip_ref:

        zip_ref.extractall(
            extract_path
        )

    macosx_folder = (
        extract_path / "__MACOSX"
    )

    if macosx_folder.exists():

        shutil.rmtree(
            macosx_folder
        )

    patient_folder = (
        extract_path /
        extract_path.stem
    )

    result = run_inference(
        patient_folder
    )

    return result

@app.get(
    "/result/slices/{slice_id}.png"
)
async def get_slice(
    slice_id: int
):

    return FileResponse(
        f"outputs/slices/{slice_id}.png"
    )

@app.get("/result/{filename}")
def get_result(filename: str):

    file_path = (
        Path("outputs") / filename
    )

    return FileResponse(file_path)