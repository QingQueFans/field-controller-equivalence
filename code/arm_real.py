"""现实不理想因素下的 A/B 对照：力矩饱和 + 测量噪声 + 控制延迟"""
import numpy as np, mujoco, math, sys, csv
sys.path.insert(0,"/mnt/backup/qingque_tbc")
from ur10e_scene import load, ik, X0

def ref_at(start,goal,t,Tr=2.0):
    if t>=Tr: return goal.copy(), np.zeros(2)
    s=t/Tr; s=s*s*(3-2*s); return start+(goal-start)*s,(goal-start)*(6*s*(1-s)/Tr)

def run(mode="A",off_mm=0.0,bias=0.02,T=6.0,Kp=200.0,Kv=60.0,Ki=0.0,
        tau_max=80.0,meas_noise=0.0005,delay=3,seed=0,rp=0.0005,lpf=1.0,hyst=False,shape='circle',dist='const',pload=0.0,geo_int=0.0):
    m,d=load(0.0); m.actuator_gainprm[:,0]=0; m.actuator_biasprm[:,:3]=0
    rng=np.random.default_rng(seed)
    goal=np.array([X0+0.022,0.0]); start=goal+np.array([-0.10,off_mm/1000.0])
    q,_=ik(m,d,(start[0],start[1],0.20),zdir=(0,0,-1),restarts=4)
    d.qpos[:6]=q; mujoco.mj_forward(m,d)
    site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"tool_tip_site")
    jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
    integ=np.zeros(2); dt=m.opt.timestep; buf=[]; tau_prev=np.zeros(6)
    p_filt=np.array(d.site_xpos[site][:2])
    latched=False; x_latch=np.zeros(2); goff=np.zeros(2)
    for k in range(int(T/dt)):
        t=k*dt; mujoco.mj_forward(m,d)
        p_raw=np.array(d.site_xpos[site][:2])+rng.normal(0,meas_noise,2)
        p = p_raw if k==0 else p_filt*(1-lpf)+p_raw*lpf
        p_filt=p.copy()
        mujoco.mj_jacSite(m,d,jp,jr,site)
        J=np.vstack([jp[:,:6],jr[:,:6]])
        if dist=="sine":   db=bias*math.sin(2*math.pi*2.0*t)
        elif dist=="drift": db=bias*math.sqrt(t)      # 随机游走式增长
        else:               db=bias
        vee=J[:2,:6]@d.qvel[:6]+np.array([0.0,db])
        xr,vr=ref_at(start,goal,t); r=np.linalg.norm(goal-p)
        on = r<0.06
        if shape=="ellipse": on = ((p[0]-goal[0])/0.06)**2+((p[1]-goal[1])/0.03)**2 < 1.0
        elif shape=="corridor": on = (r<0.06) and (abs(p[1]-goal[1])<0.01)
        if mode!="A" and on:
            if hyst:
                if (not latched) and r<rp:
                    latched=True; x_latch=p.copy()
                if latched:
                    xr=x_latch.copy(); vr=np.zeros(2)
                else:
                    xr=goal.copy()+goff; vr=0.8*(goal-p)/(r+1e-12)*min(0.5,5*r)
            else:
                xr=goal.copy()+goff
                vr=(10.0*(goal-p)) if r<rp else (0.8*(goal-p)/(r+1e-12)*min(0.5,5*r))
        e=xr-p
        if geo_int>0: goff=np.clip(goff+geo_int*e*dt,-rp,rp); xr=xr+goff
        if Ki>0: integ=np.clip(integ+e*dt,-0.002,0.002)
        F=Kp*e+Kv*(vr-vee)+Ki*integ
        tau=np.clip(J.T@np.concatenate([F,[0,0,0,0]])+d.qfrc_bias[:6],-tau_max,tau_max)
        buf.append(tau)
        if len(buf)>delay: tau_prev=buf.pop(0)
        d.qfrc_applied[:6]=tau_prev if delay>0 else tau
        if pload:
            bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"tool")
            d.xfrc_applied[bid][:2]=[0.0,pload]
        mujoco.mj_step(m,d)
    p=np.array(d.site_xpos[site][:2])
    return float(np.linalg.norm(goal-p)*1000)

if __name__=="__main__":
    rows=[]
    print(f"{'mode':>9}{'bias':>6}{'err':>9}")
    for bias in [0.0,0.02,0.05]:
        for mode,ki,lbl in [("A",0,"path"),("B",0,"field"),("A",2000,"path+I"),("C",2000,"field+I")]:
            e=run(mode,0,bias=bias,Ki=ki)
            rows.append(dict(bias=bias,mode=lbl,err_mm=round(e,3)))
            print(f"{lbl:>9}{bias:6.2f}{e:9.3f}",flush=True)
    with open("experiments/data/arm_real.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
