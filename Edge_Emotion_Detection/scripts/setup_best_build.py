import os, hashlib, sys, urllib.request

MODEL_URL = "https://huggingface.co/webml/models-moved/resolve/0e73dc31942fbdbbd135d85be5e5321eee88a826/emotion-ferplus-8.onnx?download=true"
SHA256 = "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c"

def sha256sum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    dst_dir = os.path.join(os.path.dirname(__file__), "..", "app", "models")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.abspath(os.path.join(dst_dir, "emotion-ferplus-8.onnx"))
    if os.path.exists(dst):
        print(f"Model already exists at {dst}")
        try:
            digest = sha256sum(dst)
            print(f"Existing file SHA256: {digest}")
            if digest.lower() == SHA256.lower():
                print("Checksum OK. Nothing to do.")
                return
            else:
                print("Checksum mismatch. Re-downloading...")
        except Exception as e:
            print("Checksum failed, re-downloading...", e)
    print("Downloading FER+ ONNX model...\n ", MODEL_URL)
    urllib.request.urlretrieve(MODEL_URL, dst)
    digest = sha256sum(dst)
    if digest.lower() != SHA256.lower():
        print(f"ERROR: Checksum mismatch after download. Expected {SHA256}, got {digest}")
        sys.exit(2)
    print("Download complete and verified:", dst)

if __name__ == "__main__":
    main()
