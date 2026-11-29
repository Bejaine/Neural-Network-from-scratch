import numpy as np
import gzip, struct, os


def read_idx(path):
    """
    Reading an IDX file
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load_data(folder):
    folder = os.path.expanduser(folder)

    def find(stem):
        for name in os.listdir(folder):
            if name.startswith(stem) and "Zone.Identifier" not in name:
                return os.path.join(folder, name)
        raise FileNotFoundError(stem)

    X_train = read_idx(find("train-images")).reshape(-1, 784).astype(np.float32) / 255.0
    y_train = read_idx(find("train-labels")).astype(np.int64)
    X_test = read_idx(find("t10k-images")).reshape(-1, 784).astype(np.float32) / 255.0
    y_test = read_idx(find("t10k-labels")).astype(np.int64)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_data("../dataset/")
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    print(X_train.min(), X_train.max(), np.bincount(y_train))