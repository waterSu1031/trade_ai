from setuptools import setup, find_packages
from pathlib import Path

# README 읽기
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text() if (this_directory / "README.md").exists() else ""

setup(
    name="trade-ai",
    version="0.1.0",
    author="Trade AI Team",
    author_email="",
    description="AI-powered automated trading system with technical, portfolio, and fundamental analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/trade-ai",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Office/Business :: Financial :: Investment",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "yfinance>=0.2.0",
        "matplotlib>=3.5.0",
        "pyyaml>=6.0",
        "colorlog>=6.6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.1.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.971",
        ],
        "viz": [
            "plotly>=5.10.0",
            "seaborn>=0.11.0",
        ],
        "rl": [
            "stable-baselines3>=1.6.0",
            "gym>=0.26.0",
        ],
        "nlp": [
            "transformers>=4.25.0",
            "nltk>=3.7",
            "spacy>=3.4.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "trade-tech-train=trade_tech.train:main",
            "trade-tech-predict=trade_tech.predict:main",
            "trade-port-train=trade_port.train:main",
            "trade-fund-train=trade_fund.train:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json"],
    },
)