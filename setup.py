from setuptools import setup, find_packages

setup(
    name='ai-trainer',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'numpy==1.22.3',
        'scikit-learn==1.0.2',
        'pandas==1.4.2'
    ]
)