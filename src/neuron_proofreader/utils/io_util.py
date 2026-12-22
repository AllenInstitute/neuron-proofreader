"""
Created on Sun July 16 14:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Routines for reading, writing, and listing files on local disk, GCS, and S3.

"""

from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor
from google.cloud import storage
from io import BytesIO
from tqdm import tqdm
from zipfile import ZipFile

import boto3
import json
import os
import shutil

from arborist.utils import util as arborist_io

# Share local and cloud path conventions with the skeleton loader.
is_gcs_path = arborist_io.is_gcs_path
is_s3_path = arborist_io.is_s3_path
listdir = arborist_io.listdir
parse_cloud_path = arborist_io.parse_cloud_path
read_zip = arborist_io.read_zip_entry


# --- Directories ---
def list_paths(dir_path, extension=""):
    """List local paths or cloud object URIs matching the extension."""
    if is_gcs_path(dir_path):
        return list_gcs_paths(dir_path, extension)
    if is_s3_path(dir_path):
        return list_s3_paths(dir_path, extension)
    return [os.path.join(dir_path, f) for f in listdir(dir_path, extension)]


def list_subdirs(path, keyword=None, return_paths=False):
    """Return sorted, nonhidden subdirectories matching an optional keyword."""
    with os.scandir(path) as entries:
        names = (
            entry.path if return_paths else entry.name
            for entry in entries
            if not entry.name.startswith(".") and entry.is_dir()
        )
        return sorted(name for name in names if not keyword or keyword in name)


def mkdir(dir_path, delete=False):
    """Create a directory, optionally removing its existing contents first."""
    if delete:
        rmdir(dir_path)
    os.makedirs(dir_path, exist_ok=True)


def rmdir(dir_path):
    """Remove the directory tree if it exists."""
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)


# --- ZIP archives ---
def list_files_in_zip(zip_content):
    """List member names in a ZIP supplied as bytes."""
    with ZipFile(BytesIO(zip_content)) as archive:
        return archive.namelist()


def set_filename_in_zip(zipfile, name):
    """Find an unused SWC name, adding a numeric suffix on collisions."""
    filename = f"{name}.swc"
    suffix = 0
    while True:
        try:
            zipfile.getinfo(filename)
        except KeyError:
            return filename
        filename = f"{name}.{suffix}.swc"
        suffix += 1


def combine_zips(zip_paths, output_zip_path):
    """Combine archives, keeping the first file with each name."""
    seen = set()
    with ZipFile(output_zip_path, "w") as output:
        for path in tqdm(zip_paths, desc="Combine ZIPs"):
            with ZipFile(path) as archive:
                for item in archive.infolist():
                    if item.filename in seen:
                        print("File Conflict:", item.filename)
                        continue
                    seen.add(item.filename)
                    output.writestr(item, archive.read(item.filename))


# --- Text and JSON ---
def read_json(path):
    """Read JSON from a local file or cloud object."""
    return json.loads(read_txt(path))


def read_txt(path, client=None):
    """Read text locally or with an optional GCS or S3 client."""
    if is_s3_path(path):
        return read_s3_txt(path, client=client)
    if is_gcs_path(path):
        return read_gcs_txt(path, client=client)
    with open(path) as f:
        return f.read()


def update_txt(path, text, verbose=True):
    """Append a line of text and optionally echo it to stdout."""
    if verbose:
        print(text)
    with open(path, "a") as f:
        f.write(text + "\n")


def write_json(path, contents):
    """Write a JSON value to a local file."""
    with open(path, "w") as f:
        json.dump(contents, f)


def write_list(path, my_list):
    """Write one item per line."""
    with open(path, "w") as f:
        f.writelines(f"{item}\n" for item in my_list)


def write_txt(path, contents):
    """Write text to a local file."""
    with open(path, "w") as f:
        f.write(contents)


# --- GCS ---
def get_google_swcs_prefix(root_prefix, brain_id, segmentation_id):
    """Find the SWC prefix in either whole-brain directory layout."""
    for parts in ((brain_id, "whole_brain"), ("whole_brain", brain_id)):
        path = os.path.join(root_prefix, *parts)
        if check_gcs_prefix_exists(path):
            prefix = os.path.join(path, segmentation_id)
            return os.path.join(prefix, get_google_swcs_dirname(prefix))
    raise FileNotFoundError(f"No SWCs for {brain_id} under {root_prefix}")


def get_google_swcs_dirname(prefix):
    """Return the first SWC directory name, defaulting to 'swcs'."""
    for path in list_gcs_subprefixes(prefix):
        name = os.path.basename(path.rstrip("/"))
        if "swc" in name:
            return name
    return "swcs"


def check_gcs_file_exists(path):
    """Check for an exact object name, not just a matching prefix."""
    bucket, key = parse_cloud_path(path)
    return storage.Client().bucket(bucket).blob(key).exists()


def check_gcs_prefix_exists(prefix):
    """Check for any object under a GCS directory."""
    bucket, key = parse_cloud_path(prefix)
    blobs = (
        storage.Client()
        .bucket(bucket)
        .list_blobs(prefix=key.rstrip("/") + "/", max_results=1)
    )
    return any(blobs)


def list_gcs_paths(path, extension=""):
    """List sorted GCS paths containing the requested substring."""
    bucket, prefix = parse_cloud_path(path)
    blobs = storage.Client().bucket(bucket).list_blobs(prefix=prefix)
    return sorted(
        f"gs://{bucket}/{blob.name}"
        for blob in blobs
        if extension in blob.name
    )


def list_gcs_subprefixes(path):
    """List direct child prefixes relative to the bucket, ending in '/'."""
    bucket, prefix = parse_cloud_path(path)
    blobs = storage.Client().list_blobs(
        bucket, prefix=prefix.rstrip("/") + "/", delimiter="/"
    )
    return [child for page in blobs.pages for child in page.prefixes]


def read_gcs_txt(prefix, client=None):
    """Download a GCS object as text."""
    bucket, key = parse_cloud_path(prefix)
    client = client or storage.Client()
    return client.bucket(bucket).blob(key).download_as_text()


# --- S3 ---
def list_s3_paths(path, extension=""):
    """List all public S3 objects under a prefix matching the suffix."""
    bucket, prefix = parse_cloud_path(path)
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    paginator = client.get_paginator("list_objects_v2")
    return [
        f"s3://{bucket}/{obj['Key']}"
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", ())
        if obj["Key"].endswith(extension)
    ]


def read_s3_txt(prefix, client=None):
    """Read an S3 object as UTF-8, using anonymous access by default."""
    bucket, key = parse_cloud_path(prefix)
    client = client or boto3.client(
        "s3", config=Config(signature_version=UNSIGNED)
    )
    return client.get_object(Bucket=bucket, Key=key)["Body"].read().decode()


def upload_dir_to_s3(dir_path, bucket_name, prefix):
    """Upload a directory tree with one client and a shared worker pool."""
    client = boto3.client("s3")

    def upload(path):
        """Preserve each file's path relative to the source directory."""
        key = os.path.join(prefix, os.path.relpath(path, dir_path))
        client.upload_file(path, bucket_name, key)

    # Consume the results so upload failures propagate to the caller.
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(upload, _local_files(dir_path)))


def _local_files(directory):
    """Yield files recursively without following directory symlinks."""
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _local_files(entry.path)
            elif entry.is_file():
                yield entry.path


def upload_file_to_s3(src_path, bucket_name, dst_path):
    """Upload a local file to an S3 object key."""
    boto3.client("s3").upload_file(src_path, bucket_name, dst_path)
