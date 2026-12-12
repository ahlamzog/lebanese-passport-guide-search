"""Install missing CAMeL data, then load the notebook's pretrained resources."""
import shutil
import subprocess
import threading

_DATA_INSTALL_LOCK = threading.RLock()


def install_data(package):
    """The package names are internal constants, never user-provided commands."""
    with _DATA_INSTALL_LOCK:
        command = shutil.which("camel_data")
        if command is None:
            raise RuntimeError("CAMeL data installer is unavailable")
        subprocess.run([command, "--update"], check=True, timeout=180)
        subprocess.run([command, "--install", package], check=True, timeout=900)


def load_model():
    from camel_tools.dialectid import DIDModel26
    from camel_tools.dialectid.common import PretrainedModelError
    try:
        return DIDModel26.pretrained()
    except (PretrainedModelError, FileNotFoundError, OSError):
        print("Installing missing Arabic dialect data.", flush=True)
        install_data("dialectid-model26")
    return DIDModel26.pretrained()


def load_morphology_model():
    from camel_tools.disambig.mle import MLEDisambiguator
    from camel_tools.morphology.database import MorphologyDB
    from camel_tools.morphology.analyzer import Analyzer
    from camel_tools.utils.charmap import CharMapper

    def construct():
        database = MorphologyDB.builtin_db("calima-msa-r13", "a")
        # Match the notebook: do not apply CAMeL's broad ة/ه or ى/ي lookup map.
        analyzer = Analyzer(database, norm_map=CharMapper({"ـ": ""}), cache_size=10000)
        model = MLEDisambiguator.pretrained("calima-msa-r13", analyzer=analyzer,
                                             top=1, cache_size=10000)
        if "d3tok" not in model.tok_feats():
            raise RuntimeError("The morphology model does not support D3 tokenization")
        return model

    try:
        return construct()
    except (FileNotFoundError, OSError):
        print("Installing missing Arabic morphology data.", flush=True)
        install_data("disambig-mle-calima-msa-r13")
    return construct()


if __name__ == "__main__":
    print("Morphology resource:", type(load_morphology_model()).__name__)
    print("Dialect resource:", load_model().predict(["ما المستندات المطلوبة؟"])[0].top)
