# Contributing to ML Model Monitoring & Drift Detection Platform

Hii, welcome to contributing :)

Contributions of all kinds are welcome, including bug fixes, feature improvements, documentation updates, testing, and suggestions.

## Getting Started

### 1. Fork the Repository

Fork the repository to your GitHub account, then clone your fork:

```bash
git clone https://github.com/YOUR_USERNAME/Model_Drift_Detection.git
cd Model_Drift_Detection
```

### 2. Set Up the Environment

Create and activate a virtual environment.

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Where to Contribute

The project is organized into the following areas:

- `src/` – Data processing, drift detection, monitoring, and model evaluation logic.
- `app.py` – Preconfigured monitoring dashboard.
- `app_upload.py` – CSV upload based monitoring dashboard.
- `test_engine.py` – Monitoring engine smoke test.
- `data/` – Reference and production datasets and generated monitoring results.

You can contribute by improving existing functionality or proposing new monitoring capabilities.

## Development Guidelines

- Write readable, modular, and maintainable Python code.
- Use meaningful variable and function names.
- Handle invalid inputs and edge cases appropriately.
- Avoid introducing unnecessary dependencies.
- Update documentation when functionality or usage changes.
- Keep sensitive information, API keys, virtual environments, and large generated files out of Git commits.

## Testing Your Changes

Run the existing monitoring engine smoke test:

```bash
python test_engine.py
```

This script currently relies on the generated California Housing reference and production datasets being available.

If you modify the monitoring engine, please test the affected functionality and include details of the tests performed in your pull request.

## Reporting Bugs and Suggesting Features

Before opening an issue, check whether a similar issue already exists.

When reporting a bug, include:

- A clear description of the problem.
- Steps to reproduce it.
- Expected and actual behavior.
- Relevant error messages or screenshots.
- Your Python version and operating system.

For feature requests, explain the proposed functionality and why it would be useful.

## Submitting a Pull Request

1. Create a new branch for your changes:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and test them.

3. Commit your changes with a meaningful message:

   ```bash
   git add .
   git commit -m "Describe your changes"
   ```

4. Push your branch:

   ```bash
   git push origin feature/your-feature-name
   ```

5. Open a pull request against the `main` branch of this repository.

6. Describe what you changed, why you changed it, and how you tested it.

Please keep pull requests focused on a specific improvement.

## Questions and Discussions

If you have questions, encounter difficulties, or want to discuss a potential improvement, feel free to open a GitHub issue.

thank you for helping improve this project <3