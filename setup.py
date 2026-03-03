from setuptools import find_packages, setup

setup(
    name="clawtutor",
    version="0.1.0",
    description="Multi-model closed-loop trainer for OpenClaw",
    packages=find_packages("src"),
    package_dir={"": "src"},
    include_package_data=True,
    install_requires=[
        "aiohttp>=3.9",
        "websockets>=12.0",
        "fastapi>=0.115",
        "uvicorn>=0.30",
    ],
)
