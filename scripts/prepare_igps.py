"""Rebuild the published IGPS candidate features from the pinned inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from transformers import AutoTokenizer, EsmForMaskedLM
from proselector.igps import AA

BGS = ("Ss", "Tm", "Tt")
ROOT = Path(__file__).resolve().parents[1]

def prepare(source, model_dir):
    seqs={r.id:str(r.seq).upper() for r in SeqIO.parse(source/'PF00218_full-Aln_fixed.fasta','fasta')}
    templates={b:np.array(list(seqs[b])) for b in BGS}
    alignment=np.array([list(q) for q in sorted(set(q for k,q in seqs.items() if k not in BGS))])
    keep=np.ones(len(alignment),bool)
    for template in templates.values():
        overlap=(alignment!='-') & (template!='-')
        counts=overlap.sum(1)
        keep &= ~((counts>=0.8*(template!='-').sum()) & (((alignment==template)&overlap).sum(1)>=0.9*counts))
    alignment=alignment[keep]
    raw=pd.read_csv(source/'db-fitness.csv')
    clean=raw.loc[(raw.mmei=='no')&(raw.mutstop=='no')&(raw.mutwt=='no')&np.isfinite(raw.fitness)&(raw.fitness.abs()>1e-4)].copy()
    assert not clean.duplicated(['organism','pos','mutaa']).any()
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=EsmForMaskedLM.from_pretrained(model_dir,local_files_only=True).eval()
    torch.set_num_threads(4)
    result=[]
    for b,offset in zip(BGS,[26,31,34]):
        dna=next(source.glob(b+'*.fa')).read_text().strip().upper()
        if b=='Tt': dna=str(next(SeqIO.parse(source/'Tt_assay.fasta','fasta')).seq)
        construct=str(Seq(dna[:len(dna)//3*3]).translate()).split('*')[0]
        ref=seqs[b].replace('-','')
        offsets=range(-40,51)
        scores=[sum(ch==ref[i+d] for i,ch in enumerate(construct) if 0<=i+d<len(ref)) for d in offsets]
        assert offsets[int(np.argmax(scores))]==offset and scores.count(max(scores))==1
        tokens=tok(construct,return_tensors='pt')['input_ids']
        assert tokens.shape[1]==len(construct)+2
        cols=np.flatnonzero(templates[b]!='-')
        for pos,g in clean[clean.organism==b].groupby('pos'):
            wt=construct[pos-offset-1]
            assert (g.wtaa==wt).all()
            col=alignment[:,cols[pos-1]]
            masked=tokens.clone()
            masked[0,pos-offset]=tok.mask_token_id
            with torch.inference_mode():
                logits=model(masked).logits[0,pos-offset].numpy()
            for row in g.itertuples():
                a=row.mutaa
                assert a in AA and wt!=a
                profile=np.log((1+(col==a).sum())/(1+(col==wt).sum()))
                esm=float(logits[tok.convert_tokens_to_ids(a)]-logits[tok.convert_tokens_to_ids(wt)])
                result.append((b,pos,wt,a,esm,profile,row.fitness))
    df=pd.DataFrame(result,columns=['bg','pos','wt','aa','esm','profile','fitness'])
    df.sort_values(['bg','pos','aa'],inplace=True,ignore_index=True)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    hashes = json.loads((ROOT / "configs/igps_inputs.json").read_text())
    for name, expected in hashes.items():
        directory = args.model_dir if name == "model.safetensors" else args.source
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected content for {name}")
    data = prepare(args.source, args.model_dir)
    if len(data) != 4478:
        raise ValueError("Candidate universe changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
