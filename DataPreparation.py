import pandas as pd

def read_csv(url):
    return pd.read_csv(url)

def prepare_index(df):
    df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})
    return df

def prepare_text(text):
    punctuation = '!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    stop_words = [
        'a', 'an', 'the',
        'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about',
        'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between',
        'and', 'or', 'but', 'if', 'because', 'as', 'while', 'although',
        'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
        'my', 'your', 'his', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs',
        'be', 'is', 'am', 'are', 'was', 'were', 'been', 'being', 'have', 'has', 'had', 'having',
        'do', 'does', 'did', 'doing', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
        'this', 'that', 'these', 'those', 'there', 'here', 'when', 'where', 'why', 'how',
        'all', 'any', 'both', 'each', 'few', 'most', 'other', 'some', 'such',
        'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
        'just', 'now', 'then', 'also', 'even', 'back', 'get', 'got', 'go', 'goes', 'going', 'went', 'gone',
        'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
    ]
    for char in punctuation:
        text = text.replace(char, '')
    text = text.lower()
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return filtered_words

def div_train_test(df):
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    split = int(len(df) * 0.7)
    data_train = df[:split]
    data_test = df[split:]

    x_train = data_train['Message'].tolist()
    y_train = data_train['Category'].tolist()
    x_test = data_test['Message'].tolist()
    y_test = data_test['Category'].tolist()
    return (x_train, y_train, x_test, y_test)

