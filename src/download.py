"""Download the public datasets into data/ (works in Colab and on a laptop)."""
import os
import urllib.request
import zipfile

KUAIREC_URL = "https://zenodo.org/records/18164998/files/KuaiRec.zip"
COAT_URL = "https://www.cs.cornell.edu/~schnabts/mnar/coat.zip"


def _download_and_unzip(url, data_dir):
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, os.path.basename(url))
    if not os.path.exists(zip_path):
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    os.remove(zip_path)


def get_kuairec(data_dir="data"):
    """Return the folder that contains small_matrix.csv (downloads once, ~430 MB)."""
    target = os.path.join(data_dir, "KuaiRec", "data")
    if not os.path.exists(os.path.join(target, "small_matrix.csv")):
        _download_and_unzip(KUAIREC_URL, data_dir)
    return target


def get_coat(data_dir="data"):
    """Return the folder that contains Coat's train.ascii and test.ascii."""
    target = os.path.join(data_dir, "coat")
    if not os.path.exists(os.path.join(target, "train.ascii")):
        _download_and_unzip(COAT_URL, data_dir)
    return target


def get_yahoo_r3(data_dir="data"):
    """Yahoo! R3 cannot be downloaded automatically.

    Request it at https://webscope.sandbox.yahoo.com (dataset R3), then put
    ydata-ymusic-rating-study-v1_0-train.txt and ...-test.txt in data/yahoo_r3/.
    Returns the folder, or None if the files are not there yet.
    """
    target = os.path.join(data_dir, "yahoo_r3")
    ok = os.path.exists(os.path.join(target, "ydata-ymusic-rating-study-v1_0-train.txt"))
    if not ok:
        print("Yahoo! R3 not found in", target, "- skipping it (see get_yahoo_r3 docstring).")
    return target if ok else None
