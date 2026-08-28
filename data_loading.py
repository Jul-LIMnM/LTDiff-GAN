import numpy as np
import os

def MinMaxScaler(data):
    """Min Max normalizer.
    Args:
      - data: original data

    Returns:
      - norm_data: normalized data
    """
    numerator = data - np.min(data, 0)
    denominator = np.max(data, 0) - np.min(data, 0)
    norm_data = numerator / (denominator + 1e-7)
    return norm_data


def sine_data_generation(no, seq_len, dim):
    """Sine data generation.
    Args:
      - no: the number of samples
      - seq_len: sequence length of the time-series
      - dim: feature dimensions

    Returns:
      - data: generated data
    """
    # Initialize the output
    data = list()

    # Generate sine data
    for i in range(no):
        # Initialize each time-series
        temp = list()
        # For each feature
        for k in range(dim):
            # Randomly drawn frequency and phase
            freq = np.random.uniform(0, 0.1)
            phase = np.random.uniform(0, 0.1)

            # Generate sine signal based on the drawn frequency and phase
            temp_data = [np.sin(freq * j + phase) for j in range(seq_len)]
            temp.append(temp_data)

        # Align row/column
        temp = np.transpose(np.asarray(temp))
        # Normalize to [0,1]
        temp = (temp + 1) * 0.5
        # Stack the generated data
        data.append(temp)

    return data


def _load_csv_with_fallback_encodings(file_path, delimiter=",", skiprows=1):
    """Try multiple encodings to avoid crashing on dataset-specific CSV encodings."""
    encodings = ["utf-8-sig", "gb18030", "gbk", "latin1"]
    last_error = None

    for enc in encodings:
        try:
            return np.loadtxt(file_path, delimiter=delimiter, skiprows=skiprows, encoding=enc)
        except UnicodeDecodeError as err:
            last_error = err

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Unable to decode {file_path} with encodings {encodings}. Last error: {last_error}",
    )


def load_data_minmax(data_dir, data_name):
    """Return per-variable source-data minima and maxima for inverse scaling."""
    assert data_name in ['data', 'stock']
    filename = 'stock_data.csv' if data_name == 'stock' else 'data.csv'
    raw_data = _load_csv_with_fallback_encodings(os.path.join(data_dir, filename))
    if raw_data.ndim != 2 or raw_data.shape[0] == 0:
        raise ValueError(
            f"Source data must be a non-empty 2D table, got {raw_data.shape}."
        )
    return np.min(raw_data, axis=0), np.max(raw_data, axis=0)


def real_data_loading(data_dir, data_name, seq_len):
    """Load and preprocess real-world datasets.
    Args:
      - data_name: stock or energy
      - seq_len: sequence length
    Returns:
      - data: preprocessed data.
    """

    assert data_name in ['data','stock']

    ori_data = []
    if data_name == 'stock':
        ori_data = _load_csv_with_fallback_encodings(os.path.join(data_dir, 'stock_data.csv'))
    elif data_name == 'data':
        ori_data = _load_csv_with_fallback_encodings(os.path.join(data_dir, 'data.csv'))

    # Flip the data to make chronological data
    ori_data = ori_data[::-1]
    # Normalize the data
    ori_data = MinMaxScaler(ori_data)

    # Preprocess the dataset
    temp_data = []
    # Cut data by sequence length
    for i in range(0, len(ori_data) - seq_len + 1):
        _x = ori_data[i:i + seq_len]
        temp_data.append(_x)

    # Mix the datasets (to make it similar to i.i.d)
    idx = np.random.permutation(len(temp_data))#生成随机排列
    data = []
    for i in range(len(temp_data)):
        data.append(temp_data[idx[i]])

    return data  #得到归一化、打乱后的时间序列数据
