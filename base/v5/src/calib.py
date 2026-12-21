from qwen import *
def data():
    docs=json.loads((BASE/'data'/'calibration.json').read_text())
    ids=np.array([TOKEN.encode(x,add_special_tokens=False).ids[:128] for x in docs[2:]])
    assert ids.shape==(6,128)
    return ids
