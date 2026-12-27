.DEFAULT_GOAL := check
PYTHON ?= python3
RELEASE_KIND := $(filter major minor patch,$(MAKECMDGOALS))

.PHONY: help coverage clean readme-check editable build test quality check docs thumbnails native readme release-check tag release major minor patch

help:
	@echo "Development: editable quality test coverage check docs build clean"
	@echo "Maintenance: readme readme-check release-check tag release"
	@echo "Engine: native thumbnails"

coverage:
	$(PYTHON) -m pytest --cov=OptiFEM --cov-report=term-missing --cov-report=xml:coverage.xml

clean:
	$(RM) -r build dist htmlcov .pytest_cache .ruff_cache .coverage coverage.xml

editable:
	$(PYTHON) -m pip install -e ".[dev,documentation]"

test:
	$(PYTHON) -m pytest

quality: readme-check
	$(PYTHON) tools/sync_geometry.py
	$(PYTHON) -m ruff check OptiFEM tests tools examples validation docs/examples docs/cover.py docs/cad_previews.py docs/thumbnails.py docs/source/conf.py setup.py
	$(PYTHON) -m ruff format --check OptiFEM tests tools examples validation docs/examples docs/cover.py docs/cad_previews.py docs/thumbnails.py docs/source/conf.py setup.py

readme-check:
	$(PYTHON) -m martinpdes_maintenance.cli readme --check

check: quality test release-check

build:
	$(PYTHON) -m build
	$(PYTHON) -m twine check --strict dist/*

native:
	cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
	cmake --build build/native --config Release --parallel 2
	ctest --test-dir build/native -C Release --output-on-failure

docs:
	$(PYTHON) -m sphinx -W --keep-going -b html docs/source build/docs

thumbnails:
	OPTIFEM_REFRESH_GALLERY=1 $(MAKE) docs
	$(PYTHON) docs/thumbnails.py $(if $(BROWSER_PATH),--browser "$(BROWSER_PATH)",)
	OPTIFEM_REFRESH_GALLERY=1 $(MAKE) docs

readme:
	$(PYTHON) -m martinpdes_maintenance.cli readme

release-check:
	$(PYTHON) -m martinpdes_maintenance.cli check $(if $(VERSION),--version $(VERSION),)

tag:
	$(PYTHON) -m martinpdes_maintenance.cli tag "$(VERSION)"

release:
	@test "$(words $(RELEASE_KIND))" -eq 1 || { echo "usage: make release [patch|minor|major]" >&2; exit 2; }
	@set -eu; release_tag="$$($(PYTHON) -m martinpdes_maintenance.cli next $(RELEASE_KIND))"; \
	$(PYTHON) -m martinpdes_maintenance.cli tag "$$release_tag"; \
	git push origin HEAD "refs/tags/$$release_tag"

major minor patch:
	@:
