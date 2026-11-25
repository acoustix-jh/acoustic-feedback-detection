"""Virtual Venue A: deterministic shoebox image-source RIR (NumPy/SciPy).
Run: python generate_rir.py  (writes results alongside this script).
Pressure amplitudes relative to an omnidirectional source at 1 m; not SPL-calibrated.
"""
from pathlib import Path
import json, csv
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
FS = 48000
C = 343.0
L = np.array([20., 10., 4.])
ALPHA = 0.155
R = np.sqrt(1-ALPHA)
MIC = np.array([-7., 0., 0.])
SOURCES = {'source_to_mic': np.array([-8.,0.,0.]), 'mainL_to_mic': np.array([-6.,-4.5,0.])}
TMAX = 2.2 # physical path arrival cutoff, seconds
TCHECK = 1.6 # shorter path cutoff for convergence check
HALF = 40 # 81-tap windowed sinc, zero-centered; no artificial common delay

# Each image index j represents one reflected room tile along an axis.
# j=0: real source; j=-1 and +1: mirror across lower and upper wall.
# For a rectangular room and a common reflection coefficient, order=sum(abs(j)).
def images(source, duration):
    s, m = source + L/2, MIC + L/2 # corner-origin coordinates
    bound = np.ceil(C*duration/L).astype(int)+1
    axes = [np.arange(-b,b+1) for b in bound]
    pos = [j*l+np.where(j%2==0,q,l-q) for j,l,q in zip(axes,L,s)]
    dy2 = (pos[1]-m[1])[:,None]**2
    dz2 = (pos[2]-m[2])[None,:]**2
    yz2 = dy2+dz2
    yzorder = np.abs(axes[1])[:,None]+np.abs(axes[2])[None,:]
    ds, ks = [], []
    for j,x in zip(axes[0],pos[0]):
        d2 = (x-m[0])**2+yz2
        keep = d2 <= (C*duration)**2
        ds.append(np.sqrt(d2[keep]))
        ks.append(np.abs(j)+yzorder[keep])
    return np.concatenate(ds), np.concatenate(ks)

# Sum delayed impulses. Windowed sinc approximates noninteger sample delay.
# Each path's FIR kernel sums to 1, preserving its specified amplitude at DC.
def render(d, order, duration):
    n = d/C*FS
    a = R**order/d
    center = np.rint(n).astype(np.int64)
    frac = n-center
    h = np.zeros(int(np.ceil(duration*FS))+HALF+2)
    offsets = np.arange(-HALF,HALF+1)
    for start in range(0,len(d),100000):
        sl = slice(start,start+100000)
        f, b, amp = frac[sl],center[sl],a[sl]
        norm = np.zeros_like(f)
        for off in offsets:
            z=off-f
            norm += np.sinc(z)*(.5+.5*np.cos(np.pi*z/(HALF+1)))
        for off in offsets:
            z=off-f
            w=np.sinc(z)*(.5+.5*np.cos(np.pi*z/(HALF+1)))*amp/norm
            h += np.bincount(b+off, weights=w, minlength=len(h))[:len(h)]
    return h

def decay(h):
    e=np.cumsum(h[::-1]**2)[::-1]
    return 10*np.log10(np.maximum(e/e[0],1e-30))

def rt_est(h, direct_t):
    db=decay(h); t=np.arange(len(h))/FS-direct_t
    results={}
    for name,lo,hi in [('EDT',0,-10),('T20',-5,-25),('T30',-5,-35)]:
        mask=(t>=0)&(db<=lo)&(db>=hi)
        slope,b=np.polyfit(t[mask],db[mask],1)
        fit=slope*t[mask]+b
        r2=1-np.sum((db[mask]-fit)**2)/np.sum((db[mask]-db[mask].mean())**2)
        results[name]={'seconds':float(-60/slope),'r_squared':float(r2),'slope_db_per_s':float(slope),'intercept_db':float(b)}
    return results

# Independently calculate the direct and six first-order paths from wall planes.
def early_paths(source):
    rows=[]
    for label,axis,wall in [('Direct',None,None),('Rear x-',0,-10),('Front x+',0,10),('Side y-',1,-5),('Side y+',1,5),('Floor z-',2,-2),('Ceiling z+',2,2)]:
        image=source.copy(); k=int(axis is not None)
        if k: image[axis]=2*wall-image[axis]
        d=np.linalg.norm(MIC-image)
        rows.append([label,*image,float(d),float(d/C*1000),float(R**k/d)])
    return rows

def main():
    meta={'model':'Deterministic shoebox image source; constant positive real pressure reflection coefficient', 'fs_hz':FS,'speed_m_per_s':C,'room_m':L.tolist(),'microphone_m_center_origin':MIC.tolist(),'source_positions_m_center_origin':{k:v.tolist() for k,v in SOURCES.items()},'energy_absorption':ALPHA,'pressure_reflection':float(R),'sabine_rt60_s':.161*np.prod(L)/(2*(L[0]*L[1]+L[0]*L[2]+L[1]*L[2])*ALPHA),'path_cutoff_s':TMAX,'convergence_cutoff_s':TCHECK,'fractional_delay_taps':2*HALF+1,'amplitude_reference':'1 m free field amplitude = 1; no individual normalization','limitations':['omnidirectional point sources and receiver','no air absorption, scattering, furniture, audience, transducer frequency response or electronic delay','positive frequency-independent reflection coefficient, idealized symmetric room; strong coherent modes possible','finite windowed sinc approximation; small pre-ringing around arrivals','DC/very-low-frequency behavior of idealized model not a calibrated physical pressure response'],'paths':{}}
    hs={}
    with open(OUT/'early_paths.csv','w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['path','reflection','image_x_m','image_y_m','image_z_m','distance_m','arrival_ms','relative_amplitude'])
        for name,s in SOURCES.items():
            early=early_paths(s)
            writer.writerows([[name,*row] for row in early])
            d,k=images(s,TMAX)
            early_mask=k<=1
            assert early_mask.sum()==7
            assert np.allclose(np.sort(d[early_mask]),np.sort([q[4] for q in early]))
            h=render(d,k,TMAX)
            keep=d/C<=TCHECK
            h_short=render(d[keep],k[keep],TCHECK)
            td=float(np.linalg.norm(s-MIC)/C)
            rt=rt_est(h,td); short=rt_est(h_short,td)
            # Match float WAV with analysis values; no clipping or per-file normalization.
            h=h.astype(np.float32)
            wavfile.write(OUT/f'VA_{name}_IR.wav',FS,h)
            fs,check=wavfile.read(OUT/f'VA_{name}_IR.wav')
            assert fs==FS and np.array_equal(h,check) and np.isfinite(h).all()
            h=h.astype(np.float64); hs[name]=h
            nfft=262144; ff=np.fft.rfftfreq(nfft,1/FS); H=np.fft.rfft(h,nfft)
            Hs=np.fft.rfft(h_short,nfft)
            i762=np.argmin(abs(ff-762)); band=(ff>=700)&(ff<=820)
            peaks=signal.find_peaks(abs(H))[0]; p=peaks[(ff[peaks]>=700)&(ff[peaks]<=820)]
            best=p[np.argmax(abs(H[p]))] if len(p) else np.where(band)[0][np.argmax(abs(H[band]))]
            direct_idx=int(np.rint(td*FS)); maxidx=int(np.argmax(abs(h)))
            meta['paths'][name]={'path_count':len(d),'max_reflection_order':int(k.max()),'direct_arrival_ms':td*1000,'direct_nearest_sample':direct_idx,'direct_amplitude_theoretical':float(1/np.linalg.norm(s-MIC)),'direct_nearest_sample_value':float(h[direct_idx]),'peak_abs':float(abs(h).max()),'peak_sample':maxidx,'length_samples':len(h),'duration_s':len(h)/FS,'rt':rt,'short_cutoff_rt':short,'relative_l2_tail_difference_db':float(20*np.log10(np.linalg.norm(h-np.pad(h_short,(0,len(h)-len(h_short))))/np.linalg.norm(h))), 'response_at_762_db_nearest_fft_bin':float(20*np.log10(abs(H[i762]))),'largest_local_peak_700_820_hz':float(ff[best]),'largest_local_peak_700_820_db':float(20*np.log10(abs(H[best]))),'max_complex_response_change_700_820_abs':float(np.max(abs(H[band]-Hs[band]))),'direct_first_order_verified':True}
            print(name,meta['paths'][name],flush=True)
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    plot(hs,meta)


def plot(hs,meta):
    names=['source_to_mic','mainL_to_mic']; labels=['Source to microphone','Main L to microphone']
    # Time domain views, using absolute propagation delay, no alignment shifts.
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for i,(name,label) in enumerate(zip(names,labels)):
        h=hs[name]; t=np.arange(len(h))/FS
        for j,(lim,subtitle) in enumerate([(.12,'First 120 ms'),(2.21,'Full RIR')]):
            ax=axs[i,j]; ax.plot(t*1000,h,lw=.65); ax.set_xlim(0,lim*1000); ax.set_title(label+' | '+subtitle); ax.set_xlabel('Time from emission (ms)'); ax.set_ylabel('Relative pressure'); ax.grid(alpha=.2)
            if j==0:
                dt=meta['paths'][name]['direct_arrival_ms']; ax.axvline(dt,ls='--',lw=1,color='gray',label=f'Direct: {dt:.3f} ms'); ax.legend(loc='upper right')
    fig.suptitle('Virtual Venue A | Image-source impulse responses',fontsize=15); fig.savefig(OUT/'01_impulse_responses.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for name,label in zip(names,labels):
        h=hs[name]; t=np.arange(len(h))/FS-meta['paths'][name]['direct_arrival_ms']/1000
        rr=meta['paths'][name]['rt']['T30']; ln=ax.plot(t,decay(h),label=f'{label}: T30 = {rr["seconds"]:.3f} s')[0]
        tt=np.linspace((-5-rr['intercept_db'])/rr['slope_db_per_s'],(-35-rr['intercept_db'])/rr['slope_db_per_s'],100)
        ax.plot(tt,rr['slope_db_per_s']*tt+rr['intercept_db'],'--',color=ln.get_color(),lw=2)
    ax.plot([0,meta['sabine_rt60_s']],[0,-60],':',color='gray',label=f'Sabine estimate ({meta["sabine_rt60_s"]:.2f} s)'); ax.plot([0,1.3],[0,-60],'-.',color='silver',label='Design target (1.30 s)'); ax.set(xlim=(0,1.8),ylim=(-85,2),xlabel='Time after direct arrival (s)',ylabel='Integrated energy (dB)',title='Schroeder energy decay | T30 fit: -5 to -35 dB'); ax.grid(alpha=.25); ax.legend(); fig.savefig(OUT/'02_energy_decay.png',dpi=160); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for i,(name,label) in enumerate(zip(names,labels)):
        h=hs[name]; nfft=262144; f=np.fft.rfftfreq(nfft,1/FS); H=np.fft.rfft(h,nfft); mag=20*np.log10(np.maximum(abs(H),1e-12)); ph=np.angle(H,deg=True)
        ax=axs[i,0]; ax.semilogx(f[1:],mag[1:],lw=.55); ax.axvline(762,ls='--',color='gray',label='762 Hz target'); ax.set(xlim=(20,20000),xlabel='Frequency (Hz)',ylabel='Magnitude (dB re 1 m)',title=label+' | Broadband'); ax.legend(); ax.grid(alpha=.2,which='both')
        ax=axs[i,1]; band=(f>=700)&(f<=820); ax.plot(f[band],mag[band],lw=1); ax.axvline(762,ls='--',color='gray'); ax.set(xlim=(700,820),xlabel='Frequency (Hz)',ylabel='Magnitude (dB re 1 m)',title=label+' | 700–820 Hz'); ax.grid(alpha=.2)
    fig.suptitle('Acoustic path magnitude | not loop gain',fontsize=15); fig.savefig(OUT/'03_magnitude_response.png',dpi=160); plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(10,6),layout='constrained')
    for ax,name,label in zip(axs,names,labels):
        h=hs[name]; nfft=262144; f=np.fft.rfftfreq(nfft,1/FS); H=np.fft.rfft(h,nfft); band=(f>=700)&(f<=820)
        ax.plot(f[band],np.angle(H[band],deg=True),lw=.9); ax.axvline(762,ls='--',color='gray'); ax.set(xlim=(700,820),ylim=(-180,180),xlabel='Frequency (Hz)',ylabel='Wrapped phase (deg)',title=label); ax.grid(alpha=.2)
    fig.suptitle('Acoustic path phase | propagation delay preserved',fontsize=15); fig.savefig(OUT/'04_phase_response.png',dpi=160); plt.close(fig)

def add_band_analysis():
    meta=json.loads((OUT/'metadata.json').read_text())
    for name, source in SOURCES.items():
        fs,h=wavfile.read(OUT/f'VA_{name}_IR.wav')
        td=np.linalg.norm(source-MIC)/C
        bands={}
        for f in [63,125,250,500,1000,2000,4000,8000]:
            filtered=signal.sosfilt(signal.butter(4,[f/np.sqrt(2),f*np.sqrt(2)],btype='bandpass',fs=fs,output='sos'),h)
            bands[str(f)]=rt_est(filtered,td)['T30']
        meta['paths'][name]['octave_band_t30']=bands
        filtered=signal.sosfilt(signal.butter(4,[500/np.sqrt(2),1000*np.sqrt(2)],btype='bandpass',fs=fs,output='sos'),h)
        meta['paths'][name]['midband_354_1414_hz_t30']=rt_est(filtered,td)['T30']
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for name,label in [('source_to_mic','Source to microphone'),('mainL_to_mic','Main L to microphone')]:
        bands=meta['paths'][name]['octave_band_t30']; f=[int(x) for x in bands]; rt=[bands[str(x)]['seconds'] for x in f]
        ax.semilogx(f,rt,'o-',label=label,base=2)
    ax.axhline(1.3,ls='--',color='gray',label='Design target 1.30 s'); ax.set_xticks(f,labels=[str(x) for x in f]); ax.set(xlabel='Octave center frequency (Hz)',ylabel='T30 extrapolated to 60 dB (s)',title='Virtual Venue A | octave-band decay estimates'); ax.grid(alpha=.25); ax.legend(); fig.savefig(OUT/'05_octave_decay.png',dpi=160); plt.close(fig)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--absorption',type=float,default=ALPHA)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--bands-only',action='store_true')
    args=parser.parse_args()
    ALPHA=args.absorption; R=np.sqrt(1-ALPHA); OUT=args.output.resolve(); OUT.mkdir(parents=True,exist_ok=True)
    if not args.bands_only: main()
    add_band_analysis()
