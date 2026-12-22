"""Kayıt başına zaman dizileri ve iki alternatif metin kaynağı."""
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from transformers import BertModel, BertTokenizer, Wav2Vec2Model

from egit import load_data
from veri_hazirla import BASE, CLEAN, digest
from wav_features import SOURCES

BERT = "dbmdz/bert-base-turkish-cased"
REV = "b6e1de16c983e0f2c70664591ea3f22810072608"
WORDS = """açık algı beste buğu çay çekirge çene Ceren çilek defne demet demir deve deyim dil dizge düğün eğer elmacık eski fırıldak gezi gıcık göz güneş gürbüz hekim iğde ısırgan Japon kağıt karton kedi kemik kibir kiler kırgın koku konuk köy kulaç kuşluk küstah lokma lüfer melek müjde nasıl niçin ödenek oğul okul ölçüt ördek örgü pamuk pas pıhtı rıhtım saf şarap şarj satır şenlik sepet serin sevgi simit soba sucuk tahta tembel tırtıl türev ünlü utanç vurgu yankı yazım yığılmak yığın zeytin""".split()


def texts(df):
    mapping = {w.lower().translate(str.maketrans("çğıöşü","cgiosu")):w for w in WORDS}
    if set(mapping)!=set(df.word_group):
        raise ValueError(set(mapping)^set(df.word_group))
    old = pd.read_csv(BASE/"data/dataset.csv")
    old["name"] = old.file_path.str.split("/").str[-1]
    lookup = old[["name","transcription"]].drop_duplicates().set_index("name")
    if not lookup.index.is_unique:
        raise ValueError("Çelişen döküm")
    d = df[["name","word_group"]].copy()
    d["reference"] = d.word_group.map(mapping)
    d["asr"] = d.name.map(lookup.transcription).str.strip()
    if d.asr.isna().any() or d.asr.isin(["","HATA"]).any():
        raise ValueError("Eksik döküm")
    return d


@torch.inference_mode()
def speech(df):
    repo,rev = SOURCES["base"]
    m = Wav2Vec2Model.from_pretrained(repo,revision=rev,local_files_only=True,use_safetensors=False).eval()
    seq = np.empty((len(df),12,1536),np.float32)
    count = 0
    for length,g in df.groupby("samples"):
        for i in range(0,len(g),24):
            b = g.iloc[i:i+24]
            xs = []
            for row in b.itertuples():
                x,sr = sf.read(CLEAN/row.audio,dtype="int16")
                if sr!=16000 or len(x)!=length or digest(x.tobytes())!=row.pcm_hash:
                    raise ValueError(row.audio)
                x = x.astype(np.float32)/32768
                xs.append((x-x.mean())/np.sqrt(x.var()+1e-7))
            h = m(torch.from_numpy(np.stack(xs)),output_hidden_states=True).hidden_states
            frames = torch.cat([h[2],h[6]],dim=2)
            seq[b.index] = torch.nn.functional.adaptive_avg_pool1d(frames.transpose(1,2),12).transpose(1,2).numpy()
            if count//400 != (count+len(b))//400:
                print("Wav2Vec",count+len(b),flush=True)
            count += len(b)
    return seq


@torch.inference_mode()
def encode(values):
    tok = BertTokenizer.from_pretrained(BERT,revision=REV,local_files_only=True)
    model = BertModel.from_pretrained(BERT,revision=REV,local_files_only=True).eval()
    tokens,ii = np.unique(values,return_inverse=True)
    batches = []
    for i in range(0,len(tokens),64):
        batch = tok(tokens[i:i+64].tolist(),padding=True,truncation=True,max_length=32,
                    return_tensors="pt",return_special_tokens_mask=True)
        mask = (batch["attention_mask"]*(1-batch.pop("special_tokens_mask"))).unsqueeze(-1)
        if (mask.sum(1)==0).any():
            raise ValueError("Boş metin")
        h = model(**batch).last_hidden_state
        batches.append(((h*mask).sum(1)/mask.sum(1)).numpy())
    print("BERT",len(tokens),flush=True)
    return np.concatenate(batches)[ii]


if __name__=="__main__":
    torch.set_num_threads(5)
    df = load_data()[0]
    d = texts(df)
    d.to_csv(CLEAN/"mm_texts.csv",index=False)
    ref,asr = np.split(encode(np.r_[d.reference.to_numpy(str),d.asr.to_numpy(str)]),2)
    frames = speech(df)
    np.savez(CLEAN/"mm.npz",frames=frames,reference=ref,asr=asr,ids=df.pcm_hash.to_numpy(str),
             text_hash=digest((CLEAN/"mm_texts.csv").read_bytes()))
