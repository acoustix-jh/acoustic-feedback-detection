from pathlib import Path
import numpy as np, json
from scipy import signal
from scipy.io import wavfile
from scipy.fft import rfft, irfft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; ROOT=P.parent; FS=48000; B=512; D=30; NFFT=2**20

def read(p):
    fs,x=wavfile.read(p); assert fs==FS and x.ndim==1; return x.astype(float)
s=read(ROOT/'01_dry_source.L.wav'); hs=read(ROOT/'Virtual_Venue_A_RIR_calibrated/VA_source_to_mic_IR.wav'); h=read(ROOT/'Virtual_Venue_A_RIR_calibrated/VA_mainL_to_mic_IR.wav')
imp=read(ROOT/'VA_HReverb_test_impulse.wav'); wet=read(ROOT/'H-Reverb impulse.L.wav'); i0=np.argmax(abs(imp)); r=wet[i0:]/imp[i0]
# Preserve the measured response including its onset delay. No normalization of the IR other than division by the input impulse.
send_db=-15.; send=10**(send_db/20); hr=send*r.copy(); hr[0]+=1
h_eff=signal.fftconvolve(h,hr); h_eff[:np.flatnonzero(h)[0]]=0 # restore exact causality after FFT roundoff
A=10**(3/40); w0=2*np.pi*762/FS; a=np.sin(w0)/16
sos=np.vstack([signal.butter(2,80,btype='highpass',fs=FS,output='sos'),signal.butter(2,12000,btype='lowpass',fs=FS,output='sos'),np.array([[1+a*A,-2*np.cos(w0),1-a*A,1+a/A,-2*np.cos(w0),1-a/A]])/(1+a/A)])
f=np.fft.rfftfreq(NFFT,1/FS); w=2*np.pi*f/FS; base=signal.sosfreqz(sos,worN=w)[1]*np.exp(-1j*w*D); L2=rfft(h,NFFT)*base; L3=L2*rfft(hr,NFFT)
def crossing(L):
    i=np.flatnonzero((L.imag[:-1]*L.imag[1:]<0)&(L.real[:-1]>0)&(L.real[1:]>0)); frac=-L.imag[i]/(L.imag[i+1]-L.imag[i]); ff=f[i]+frac*(f[1]-f[0]); val=L.real[i]+frac*(L.real[i+1]-L.real[i]); k=-20*np.log10(val); order=np.argsort(k); return ff[order],k[order]
f2,k2=crossing(L2); f3,k3=crossing(L3); msg=float(k3[0]); freq=float(f3[0]); print('crossings V2 V3',list(zip(f2[:3],k2[:3])),list(zip(f3[:5],k3[:5])),flush=True)
N=int(np.ceil(6*FS/B))*B; t=np.arange(N)/FS; v=signal.fftconvolve(s,hs)[:N]; v=np.pad(v,(0,N-len(v)))
def sim(gdb,hpath,include_wet):
    HF=rfft(np.pad(hpath,(0,(-len(hpath))%B)).reshape(-1,B),n=2*B,axis=1); M=len(HF); assert not np.any(HF[0]); U=np.zeros((M,B+1),complex); carry=np.zeros(B); st=np.zeros((len(sos),2)); ds=np.zeros(D); y=np.zeros(N); x=np.zeros(N); z=np.zeros(N); qout=np.zeros(N); g=10**(gdb/20)
    for i in range(N//B):
        p=np.arange(1,min(i,M-1)+1); X=np.einsum('ij,ij->j',HF[p],U[(i-p)%M]) if len(p) else np.zeros(B+1,complex)
        b=irfft(X,n=2*B); sl=slice(i*B,(i+1)*B); x[sl]=b[:B]+carry; carry=b[B:]; y[sl]=v[sl]+x[sl]; z[sl]=g[sl]*y[sl]; q,st=signal.sosfilt(sos,z[sl],zi=st); q=np.r_[ds,q]; ds=q[-D:]; qout[sl]=q[:B]; U[i%M]=rfft(qout[sl],n=2*B)
    wetout=send*signal.fftconvolve(qout,r)[:N] if include_wet else np.zeros(N); u=qout+wetout
    return y,x,z,qout,wetout,u
# Same margin-relative trajectory as V2; absolute gain is recalibrated because reverb lowers MSG.
low=msg-6; high=msg+1.5; start=.25; stop=2.75; ramp=low+(high-low)*np.clip((t-start)/(stop-start),0,1); ctrl=np.minimum(ramp,msg-3)
cross=start+(stop-start)*(msg-low)/(high-low) if low<=msg<=high else None
v3=sim(ramp,h_eff,True); stable=sim(ctrl,h_eff,True); v2=sim(ramp+float(k2[0])-msg,h,False)
y,x,z,q,wetout,u=v3; yc,xc,zc,qc,wc,uc=stable
hit=np.flatnonzero((t>=(cross if cross is not None else 0))&(abs(y)>=10**(-6/20))); end=min(N,int(hit[0])+1 if len(hit) else int(5.5*FS)); tt=t[:end];
res=float(np.max(abs(x[:end]-signal.fftconvolve(u[:end],h)[:end]))); assert res<1e-8
win=signal.windows.hann(9600,sym=False); dem=np.exp(-2j*np.pi*freq*tt)
def env(q):return 20*np.log10(np.maximum(2*abs(signal.fftconvolve(q[:end]*dem,win/win.sum(),mode='same')),1e-12))
e,ec,ev,e2=env(z),env(zc),env(10**(ramp/20)*v),env(v2[2]); valid=(tt>=(cross if cross is not None else 0))&(tt<=end/FS-.1)&(e-ec>=10)&(e>=-55); ix=np.flatnonzero(signal.fftconvolve(valid.astype(float),np.ones(9600),mode='valid')>=9599.9); onset=float(ix[0]/FS) if len(ix) else None
seg=z[max(0,end-19200):end]; observed=float(f[np.argmax(abs(rfft(seg*signal.windows.hann(len(seg)),NFFT))[1:])+1]); print('end onset observed residual',end/FS,onset,observed,res,flush=True)
def save(name,x): wavfile.write(P/name,FS,x.astype(np.float32))
save('H_Reverb_IR_L.wav',r)
for name,q0 in [('01_acoustic_source.wav',v),('02_stable_preamp.wav',zc),('03_feedback_preamp_raw.wav',z),('04_mic_acoustic_sum.wav',y),('05_return_at_mic.wav',x),('06_main_output.wav',u),('07_wet_main_component.wav',wetout),('08_dry_main_component.wav',q)]:save(name,q0[:end])
boost=min(10**(8/20),.5/max(np.max(abs(z[:end])),np.max(abs(zc[:end]))));
for name,q0 in [('09_feedback_listening.wav',z),('10_stable_listening.wav',zc)]:
    a=q0[:end].copy()*boost; a[-480:]*=np.linspace(1,0,480);save(name,a)
meta=dict(fs=FS,impulse_sample=int(i0),impulse_amplitude=float(imp[i0]),ir_duration_s=len(r)/FS,send_db=send_db,send_note='assumed -15 dB, return unity; original exact send value unconfirmed',model='y=v+F*u; z=K(t)*y; q=delay(EQ(z)); u=q+send*(r*q)',MSG_V2_db=float(k2[0]),MSG_V3_db=msg,critical_V2_hz=float(f2[0]),critical_V3_hz=freq,observed_final_peak_hz=observed,gain_start_db=low,gain_end_db=high,ramp_s=[start,stop],stable_gain_cap_db=float(msg-3),cross_s=cross,onset_s=onset,onset_definition='centered 200ms demod envelope >= -55 dBFS and >=10 dB above stable control for 200ms',duration_s=end/FS,max_return_residual=res,listening_gain_db=float(20*np.log10(boost)),limitations=['mono L response only, fixed LTI approximation of plugin, no exact stereo reconstruction','original send level unconfirmed','same designed EQ and delay as V2; gain shifted to new MSG','relative units, no calibrated SPL or ADC level','IR recording ends at 2.731s total, tail at very low level but not fully recorded','no injected tone or noise'])
(P/'metadata.json').write_text(json.dumps(meta,indent=2));
fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained');ax[0].plot(tt,ramp[:end],label='Preamp gain');ax[0].plot(tt,ctrl[:end],label='Stable control');ax[0].axhline(msg,ls='--',color='gray',label='V3 MSG');ax[0].set_ylabel('Gain (dB)');ax[0].legend(); n=2400; centers=np.arange(n//2,end-n//2,n); rms=lambda q:np.array([20*np.log10(max(1e-12,np.sqrt(np.mean(q[i-n//2:i+n//2]**2)))) for i in centers]);g=10**(ramp[:end]/20)
for q0,lab in [(g*v[:end],'Source after preamp'),(g*x[:end],'Return after preamp'),(wetout,'Wet speaker component')]: ax[1].plot(tt[centers],rms(q0),label=lab)
ax[1].set(ylabel='RMS (dB re model unit)',ylim=(-100,0));ax[1].legend();ax[2].plot(tt,e,label='V3 feedback');ax[2].plot(tt,e2,label='V2 no reverb (same gain margin)');ax[2].plot(tt,ec,label='V3 stable');ax[2].set(ylabel=f'{freq:.1f} Hz amplitude (dB)',xlabel='Time (s)',ylim=(-95,0));ax[2].legend();
for a in ax:
    if cross is not None:a.axvline(cross,ls='--',color='gray')
    if onset is not None:a.axvline(onset,ls=':',color='black')
    a.grid(alpha=.2)
fig.savefig(P/'gain_and_buildup.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained');
for a,q0,lab in zip(axs,[zc,z],['V3 stable','V3 feedback']):
    ff,ts,Z=signal.stft(q0[:end],FS,nperseg=4096,noverlap=3584); m=ff<=3000; im=a.pcolormesh(ts,ff[m],20*np.log10(np.maximum(abs(Z[m]),1e-12)),shading='auto',vmin=-90,vmax=-15,cmap='magma');a.axhline(freq,ls='--',lw=.8,color='cyan');a.set(title=lab,ylabel='Hz');fig.colorbar(im,ax=a,label='STFT magnitude (dB)')
axs[1].set_xlabel('Time (s)');fig.savefig(P/'spectrogram.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,3),layout='constrained');ax.plot(np.arange(len(r))/FS,r,lw=.6);ax.set(xlabel='Time after input impulse (s)',ylabel='Amplitude',title='Measured H-Reverb L impulse response (input amplitude corrected)');ax.grid(alpha=.2);fig.savefig(P/'reverb_ir.png',dpi=150);plt.close(fig)
