from setuptools import setup, find_packages


setup(
    name="spectrotools",
    version="2.0.0",
    packages=find_packages(include=["spectrotools", "spectrotools.*"]),
    install_requires=[
        "numpy>=1.23",
        "scipy>=1.10",
        "matplotlib>=3.7",
        "astropy>=5.3",
        "ccdproc>=2.4",
        "astroscrappy>=1.1",
    ],
    python_requires=">=3.9",
    description="HFOSC spectroscopy reduction and calibration toolkit",
)
