"""Lets `python -m pytest tests` run every test file. Tests that share a folder or made-up images when their file is
run as a script share them here in the same way."""
import os
import shutil
import tempfile

import pytest


@pytest.fixture(scope='session')
def tmp():
    folder = tempfile.mkdtemp(prefix='dn_kaggle_')
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(scope='module')
def root():
    folder = tempfile.mkdtemp(prefix='dn_resume_')
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(scope='module')
def samples(request, root):
    data = os.path.join(root, 'data')
    os.makedirs(data)
    return request.module.make_samples(data)
