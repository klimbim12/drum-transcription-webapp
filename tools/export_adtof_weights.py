import os,sys,json,numpy as np
os.environ["TF_USE_LEGACY_KERAS"]="True"
sys.path.insert(0,"/home/user/work/adtof")
from adtof.model.model import Model
from adtof.io.mir import openMadmom
import madmom
model,hp=Model.modelFactory(modelName="Frame_RNN",scenario="adtofAll",fold=0)
m=model.model
out="/home/user/work/out"
# weights in order
seq=m.layers[1]
manifest=[];blobs=[]
def add(name,arr):
    arr=np.asarray(arr,dtype=np.float32); manifest.append({"name":name,"shape":list(arr.shape)}); blobs.append(arr.ravel())
for l in seq.layers:
    for w in l.weights: add(w.name,w.numpy())
for l in m.layers[3:]:
    for w in l.weights: add(w.name,w.numpy())
open(out+"/adtof_weights.bin","wb").write(np.concatenate(blobs).tobytes())
json.dump(manifest,open(out+"/adtof_manifest.json","w"))
print(sum(b.size for b in blobs))
# filterbank
fft_freqs=madmom.audio.stft.fft_frequencies(1024,44100)
fb=madmom.audio.filters.LogarithmicFilterbank(fft_freqs,num_bands=12,fmin=20,fmax=20000,norm_filters=True,unique_filters=True)
fb=np.asarray(fb); print("fb",fb.shape)
bands=[]
for j in range(fb.shape[1]):
    nz=np.nonzero(fb[:,j])[0]; s,e=int(nz[0]),int(nz[-1])+1
    bands.append([s,[round(float(v),7) for v in fb[s:e,j]]])
json.dump(bands,open(out+"/filterbank.json","w"))
# reference on first 30 s
S=openMadmom(out+"/song.mp3")
print("S",S.shape)
np.save(out+"/ref_S.npy",S[:3000,:,0])
from adtof.model.track import Track
pred=m.predict(S[None,:3000],verbose=0)[0]
np.save(out+"/ref_pred.npy",pred)
full=m.predict(S[None],verbose=0)[0]
np.save(out+"/ref_full.npy",full)
print(pred.shape,pred.max(0))
