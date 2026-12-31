"""公平对照：固定参考轨迹 / 同增益 / 抗饱和积分

A：全程跟踪参考轨迹
B：进入 60mm 后切到场（吸引+凹坑）
C：B + 限幅积分
参考轨迹预先算好（梯形速度，2s 到目标后保持）
"""
import numpy as np, mujoco, math, sys
sys.path.insert(0,"/mnt/backup/qingque_tbc")
from ur10e_scene import load, ik, X0

def ref_at(start, goal, t, Tr=2.0):
    if t>=Tr: return goal.copy(), np.zeros(2)
    s=t/Tr; s=s*s*(3-2*s)                      # smoothstep
    ds=6*s*(1-s)/Tr
    return start+(goal-start)*s, (goal-start)*ds

def run(mode="A", off_mm=0.0, bias=0.02, T=6.0, Kp=200.0, Kv=60.0, Ki=0.0, rp=0.0005):
    m,d=load(0.0); m.actuator_gainprm[:,0]=0; m.actuator_biasprm[:,:3]=0
    goal=np.array([X0+0.022,0.0]); start=goal+np.array([-0.10, off_mm/1000.0])
    q,_=ik(m,d,(start[0],start[1],0.20),zdir=(0,0,-1),restarts=4)
    d.qpos[:6]=q; mujoco.mj_forward(m,d)
    site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"tool_tip_site")
    jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
    integ=np.zeros(2); dt=m.opt.timestep
    for k in range(int(T/dt)):
        t=k*dt
        mujoco.mj_forward(m,d)
        p=np.array(d.site_xpos[site][:2])
        mujoco.mj_jacSite(m,d,jp,jr,site)
        J=np.vstack([jp[:,:6],jr[:,:6]])
        vee=J[:2,:6]@d.qvel[:6]+np.array([0.0,bias])
        xr,vr=ref_at(start,goal,t)
        r=np.linalg.norm(goal-p)
        if mode in ("B","C") and r<0.06:
            xr=goal.copy()
            vr=(10.0*(goal-p)) if r<rp else (0.8*(goal-p)/(r+1e-12)*min(0.5,5*r))
        e=xr-p
        if Ki>0:
            integ=np.clip(integ+e*dt,-0.002,0.002)
        F=Kp*e+Kv*(vr-vee)+Ki*integ
        tau=J.T@np.concatenate([F,[0,0,0,0]])+d.qfrc_bias[:6]
        d.qfrc_applied[:6]=tau; mujoco.mj_step(m,d)
    p=np.array(d.site_xpos[site][:2])
    return float(np.linalg.norm(goal-p)*1000)

if __name__=="__main__":
    print(f"{'模式':>6}{'off':>6}{'误差mm':>10}")
    for mode,ki in [("A",0.0),("B",0.0),("A",2000.0),("C",2000.0)]:
        for off in [-10,0,10]:
            lbl=mode+("+I" if ki>0 else "")
            print(f"{lbl:>7}{off:6d}{run(mode,off,Ki=ki):10.3f}",flush=True)
