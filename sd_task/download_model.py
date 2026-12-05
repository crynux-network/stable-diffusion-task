import hashlib
import os
from collections.abc import Callable
from contextlib import contextmanager

import diffusers
import requests
import validators
from diffusers import DiffusionPipeline, ModularPipeline
from huggingface_hub import (
    hf_hub_download,
    model_info,
    snapshot_download,
    try_to_load_from_cache,
)
from huggingface_hub.errors import CacheNotFound
from huggingface_hub.utils import EntryNotFoundError
from tqdm import tqdm

from sd_task.config import ProxyConfig
from sd_task.log import log


def check_and_download_model_by_name(
    model_name: str,
    loader: Callable | None,
    weights_names: list[str],
    guess_weights_name: bool,
    **kwargs,
) -> tuple[str, str]:
    hf_model_cache_dir = kwargs.pop("hf_model_cache_dir")
    external_model_cache_dir = kwargs.pop("external_model_cache_dir")
    proxy = kwargs.pop("proxy")
    variant = kwargs.pop("variant", None)
    revision = kwargs.pop("revision", None)

    if validators.url(model_name):
        return check_and_download_external_model(
            model_name, external_model_cache_dir, proxy
        )
    else:
        return check_and_download_hf_model(
            model_name,
            loader,
            weights_names,
            guess_weights_name,
            hf_model_cache_dir,
            proxy,
            variant,
            revision=revision,
        )


def get_external_model_path(
    model_name: str, external_cache_dir: str
) -> tuple[str, str]:
    weight_file_name = "model.safetensors"

    m = hashlib.sha256()
    m.update(model_name.encode("utf-8"))
    url_hash = m.hexdigest()

    model_folder = os.path.join(external_cache_dir, url_hash)
    model_file = os.path.join(model_folder, weight_file_name)
    return model_file, weight_file_name


def check_and_download_external_model(
    model_name: str, external_cache_dir: str, proxy: ProxyConfig | None
) -> tuple[str, str]:

    log("Check and download the external model file: " + model_name)

    model_file, weight_file_name = get_external_model_path(
        model_name, external_cache_dir
    )
    model_folder = os.path.dirname(model_file)

    log("The model file will be saved as: " + model_file)

    # Check if we have already cached the model file
    if os.path.isdir(model_folder):
        if os.path.isfile(model_file):
            log("Found a local cache of the model file. Skip the download")
            return model_file, weight_file_name
    else:
        os.makedirs(model_folder, mode=0o755, exist_ok=True)

    log("Model file not cached locally. Start the download...")

    # Stream to a temp file and atomically rename it to the final path, so a
    # killed download can never leave a partial file at the cached location
    temp_file = model_file + ".downloading"

    try:
        with requests_proxy_session(proxy) as proxies:
            resp = requests.get(model_name, stream=True, timeout=5, proxies=proxies)

            resp.raise_for_status()

            total_bytes = int(resp.headers.get("content-length", 0))

            written_bytes = 0
            with open(temp_file, "wb") as f, tqdm.wrapattr(
                f,
                "write",
                miniters=1,
                desc=model_file,
                total=total_bytes,
            ) as f_out:
                for chunk in resp.iter_content(chunk_size=1024):
                    if chunk:
                        f_out.write(chunk)
                        written_bytes += len(chunk)
                f_out.flush()

            if total_bytes > 0 and written_bytes != total_bytes:
                raise OSError(
                    f"Incomplete download of {model_name}: "
                    f"got {written_bytes} bytes, expected {total_bytes} bytes"
                )

        os.replace(temp_file, model_file)

        return model_folder, weight_file_name
    finally:
        if os.path.isfile(temp_file):
            os.remove(temp_file)


MODULAR_INDEX_FILENAMES = ["model_index.json", "modular_model_index.json"]
HF_IGNORE_PATTERNS = ["*.msgpack", "*.h5", "*.ot"]


def check_and_download_hf_pipeline(
    model_name: str, revision: str | None = None, **kwargs
) -> str:
    log("Check and download the Huggingface pipeline: " + model_name)

    hf_model_cache_dir = kwargs.pop("hf_model_cache_dir")
    proxy = kwargs.pop("proxy")

    call_args = {"cache_dir": hf_model_cache_dir}
    if revision is not None:
        call_args["revision"] = revision

    with requests_proxy_session(proxy):
        modular_config = _load_modular_pipeline_config(model_name, call_args)
        if modular_config is None:
            DiffusionPipeline.download(model_name, **call_args)
        else:
            _download_modular_pipeline(model_name, modular_config, call_args)

    return model_name


def _load_modular_pipeline_config(model_name: str, load_args: dict) -> dict | None:
    """Return the component index if the repository is a ModularPipeline repository, otherwise None."""
    modular_config, classic_config = ModularPipeline._load_pipeline_config(
        model_name, **load_args
    )
    if modular_config is not None:
        return modular_config
    if _is_modular_pipeline_class(classic_config["_class_name"]):
        return classic_config
    return None


def _is_modular_pipeline_class(class_name: str) -> bool:
    pipeline_class = getattr(diffusers, class_name, None)
    return isinstance(pipeline_class, type) and issubclass(
        pipeline_class, ModularPipeline
    )


def _download_modular_pipeline(
    model_name: str, modular_config: dict, load_args: dict
) -> None:
    log("Download the modular pipeline components: " + model_name)

    allow_patterns = list(MODULAR_INDEX_FILENAMES)
    for subfolder in _modular_component_subfolders(model_name, modular_config):
        allow_patterns.append(f"{subfolder}/*")

    snapshot_download(
        repo_id=model_name,
        allow_patterns=allow_patterns,
        ignore_patterns=HF_IGNORE_PATTERNS,
        **load_args,
    )


def _modular_component_subfolders(model_name: str, config: dict) -> list[str]:
    subfolders = []
    for name, value in config.items():
        if not isinstance(value, (list, tuple)):
            continue
        if len(value) == 3:
            spec = value[2]
            if spec["pretrained_model_name_or_path"].lower() == model_name.lower():
                subfolders.append(spec["subfolder"])
        elif len(value) == 2:
            subfolders.append(name)
    return subfolders


def check_and_download_hf_model(
    model_name: str,
    config_loader: Callable | None,
    weights_names: list[str],
    guess_weight_name: bool,
    hf_model_cache_dir: str,
    proxy: ProxyConfig | None,
    variant: str | None = None,
    revision: str | None = None,
) -> tuple[str, str]:
    log("Check and download the Huggingface model file: " + model_name)
    weight_file_name = ""

    with requests_proxy_session(proxy):
        # download the config file
        call_args: dict = {
            "cache_dir": hf_model_cache_dir,
        }
        if revision is not None:
            call_args["revision"] = revision
        if config_loader is not None:
            config_loader(model_name, **call_args)

        model_file = None

        for weights_name in weights_names:
            if model_file is None:
                try:
                    if variant is not None:
                        call_args["filename"] = add_variant(weights_name, variant)
                    else:
                        call_args["filename"] = weights_name
                    model_file = hf_hub_download(model_name, **call_args)
                    weight_file_name = call_args["filename"]
                except EntryNotFoundError:
                    pass

        if model_file is None:
            for idx, weights_name in enumerate(weights_names):

                if model_file is None:

                    call_args["filename"] = weights_name

                    if (not guess_weight_name) and idx == len(weights_names) - 1:
                        model_file = hf_hub_download(model_name, **call_args)
                        weight_file_name = call_args["filename"]
                    else:
                        try:
                            model_file = hf_hub_download(model_name, **call_args)
                            weight_file_name = call_args["filename"]
                        except EntryNotFoundError:
                            pass

        if model_file is None and guess_weight_name:
            weight_name = best_guess_weight_name(
                model_name, file_extension=".safetensors", revision=revision
            )

            if weight_name is None:
                weight_name = best_guess_weight_name(
                    model_name, file_extension=".bin", revision=revision
                )

                if weight_name is None:
                    # To raise the same EntryNotFound Error
                    hf_hub_download(model_name, **call_args)
                    return model_name, ""

            call_args["filename"] = weight_name
            hf_hub_download(model_name, **call_args)
            weight_file_name = weight_name

    return model_name, weight_file_name


def get_requests_proxy_url(proxy: ProxyConfig | None) -> str | None:
    if proxy is not None and proxy.host != "":

        if "://" in proxy.host:
            scheme, host = proxy.host.split("://", 2)
        else:
            scheme, host = "", proxy.host

        proxy_str = ""
        if scheme != "":
            proxy_str += f"{scheme}://"

        if proxy.username != "":
            proxy_str += f"{proxy.username}"

            if proxy.password != "":
                proxy_str += f":{proxy.password}"

            proxy_str += "@"

        proxy_str += f"{host}:{proxy.port}"

        return proxy_str
    else:
        return None


@contextmanager
def requests_proxy_session(proxy: ProxyConfig | None):
    proxy_url = get_requests_proxy_url(proxy)
    if proxy_url is not None:
        origin_http_proxy = os.environ.get("HTTP_PROXY", None)
        origin_https_proxy = os.environ.get("HTTPS_PROXY", None)
        os.environ["HTTP_PROXY"] = proxy_url
        os.environ["HTTPS_PROXY"] = proxy_url
        try:
            yield {
                "http": proxy_url,
                "https": proxy_url,
            }
        finally:
            if origin_http_proxy is not None:
                os.environ["HTTP_PROXY"] = origin_http_proxy
            else:
                os.environ.pop("HTTP_PROXY")
            if origin_https_proxy is not None:
                os.environ["HTTPS_PROXY"] = origin_https_proxy
            else:
                os.environ.pop("HTTPS_PROXY")
    else:
        yield None


def add_variant(weights_name: str, variant: str | None = None) -> str:
    if variant is not None:
        splits = weights_name.split(".")
        splits = splits[:-1] + [variant] + splits[-1:]
        weights_name = ".".join(splits)

    return weights_name


def best_guess_weight_name(
    pretrained_model_name_or_path_or_dict,
    file_extension=".safetensors",
    revision: str | None = None,
) -> str | None:

    files_in_repo = model_info(
        pretrained_model_name_or_path_or_dict, revision=revision
    ).siblings
    filenames = [f.rfilename for f in files_in_repo]
    return _pick_weight_name(
        filenames, file_extension, pretrained_model_name_or_path_or_dict
    )


def _pick_weight_name(
    filenames: list[str], file_extension: str, model_name: str
) -> str | None:
    targeted_files = [f for f in filenames if f.endswith(file_extension)]

    if len(targeted_files) == 0:
        return

    disallowed_substrings = {"scheduler", "optimizer", "checkpoint"}
    targeted_files = list(
        filter(
            lambda x: all(substring not in x for substring in disallowed_substrings),
            targeted_files,
        )
    )

    if len(targeted_files) > 1:
        raise ValueError(
            f"Provided path contains more than one weights file in the {file_extension} format. Either specify "
            f"`weight_name` in `load_lora_weights` or make sure there's only one  `.safetensors` or `.bin` file in  "
            f"{model_name}."
        )
    weight_name = targeted_files[0]
    return weight_name


def local_modular_snapshot_dir(
    model_name: str, hf_model_cache_dir: str, revision: str | None = None
) -> str:
    """Return the cached snapshot directory of a modular pipeline repository."""
    for filename in MODULAR_INDEX_FILENAMES:
        path = try_to_load_from_cache(
            model_name, filename, cache_dir=hf_model_cache_dir, revision=revision
        )
        if isinstance(path, str):
            return os.path.dirname(path)
    raise FileNotFoundError(
        f"The modular index of {model_name} is not in the local cache"
    )


def _local_snapshot_files(
    model_name: str, hf_model_cache_dir: str, revision: str | None = None
) -> list[str]:
    from huggingface_hub import scan_cache_dir

    try:
        cache_info = scan_cache_dir(hf_model_cache_dir)
    except CacheNotFound:
        return []

    for repo in cache_info.repos:
        if repo.repo_id == model_name and repo.repo_type == "model":
            revisions = sorted(
                repo.revisions, key=lambda r: r.last_modified or 0, reverse=True
            )
            if revision is not None:
                for rev in revisions:
                    if rev.commit_hash == revision or revision in getattr(
                        rev, "refs", set()
                    ):
                        return [f.file_name for f in rev.files]
                return []
            for rev in revisions:
                return [f.file_name for f in rev.files]
    return []


def best_guess_local_weight_name(
    model_name: str, hf_model_cache_dir: str, revision: str | None = None
) -> str | None:
    filenames = _local_snapshot_files(
        model_name, hf_model_cache_dir, revision=revision
    )
    weight_name = _pick_weight_name(filenames, ".safetensors", model_name)
    if weight_name is None:
        weight_name = _pick_weight_name(filenames, ".bin", model_name)
    return weight_name
