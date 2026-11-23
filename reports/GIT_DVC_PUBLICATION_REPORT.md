# GIT / DVC Publication Report

**Date:** 2026-11-23

## Repository

- Git repository: local repository initialized
- Local branch: `main`
- HEAD before final publication commit: `ecec1c61c8bab8b3e67dd6f709bedd1732e802ca`
- GitHub repository: not created yet
- GitHub URL: not available
- GitHub CLI: official portable `gh` 2.105.0 is available at `C:\Tools\gh\bin\gh.exe`
- GitHub authentication: not completed

## Tag

- Existing annotated tag: `task3`
- Existing tag object: `dd7310ee7c0b1387f867b0b2bed182f0d06c06b8`
- Existing tag commit target: `ecec1c61c8bab8b3e67dd6f709bedd1732e802ca`
- Final corrected commit: pending
- Tag move: not performed and requires explicit authorization

## DVC

- DVC status: up to date
- Local remote: `C:\Users\Asus\Desktop\DL_Project\dvc-storage`
- Local remote is default: yes
- Google Drive remote: not configured
- DVC Google Drive support: installed (`dvc[gdrive]==3.67.1`)
- Google Drive folder ID: not provided
- Google Drive authentication: not completed
- `dvc push` to Google Drive: not attempted
- `dvc pull` from Google Drive: not attempted

## Validation

- pytest: 21 tests passed
- Ruff: passed
- Fixture-only pipeline: passed
- `dvc repro`: passed for isolated stages
- PDF: 15 pages
- Candidate split: 1737 train / 371 validation / 376 test
- Candidate ID overlap: 0
- Duplicate resume-text overlap: 0

## Files published or to publish

The repository will publish code, configuration, tests, DVC metadata and reports. It must not publish:

- `.venv/`
- raw or processed datasets
- DVC cache
- credentials or environment secrets

## Recovery on a new machine

```powershell
git clone <GITHUB_REPOSITORY_URL>
cd DL_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
dvc pull
dvc repro
python -m pytest -q
```

## Remaining blockers

- GitHub account authentication.
- GitHub private repository creation.
- Google Drive folder ID.
- Google Drive OAuth approval.
- Explicit authorization before moving the `task3` tag.
