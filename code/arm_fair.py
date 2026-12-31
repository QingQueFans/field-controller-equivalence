"""等增益对照 + 积分项

A：参考直接是目标（无切换）
B：进入 60mm 后切到场
C：B + 积分项
三者 Kp/Kv 相同，扰动相同
"""
import numpy as np, mujoco, math, sys
sys.path.insert(0,"/mnt/backup/qingque_tbc")
from ur10e_scene import load, ik, X0

def run(mode="A", off_mm=0.0, bias=0.02, T=6.0, Kp=200.0, Kv=60.0, Ki=0.0, rp=0.0005):
    m,d=load(0.0); m.actuator_gainprm[:,0]=0; m.actuator_biasprm[:,:3]=0
    goal=np.array([X0+0.022,0.0]); start=goal+np.array([-0.10, off_mm/1000.0])
    q,_=ik(m,d,(start[0],start[1],0.20),zdir=(0,0,-1),restarts=4)
    d.qpos[:6]=q; mujoco.mj_forward(m,d)
    site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"tool_tip_site")
    jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
    integ=np.zeros(2); xref=start.copy(); sw=False
    for _ in range(int(T/m.opt.timestep)):
        mujoco.mj_forward(m,d)
        p=np.array(d.site_xpos[site][:2])
        mujoco.mj_jacSite(m,d,jp,jr,site)
        J=np.vstack([jp[:,:6],jr[:,:6]])
        vee=J[:2,:6]@d.qvel[:6]+np.array([0.0,bias])
        r=np.linalg.norm(goal-p)
        if mode!="A" and r<0.06: sw=True
        if sw:
            vref=(10.0*(goal-p)) if r<rp else (0.8*(goal-p)/(r+1e-12)*min(0.5,5*r))
            xref=goal
        else:
            dirv=(goal-xref)/(np.linalg.norm(goal-xref)+1e-12)
            vref=0.4*dirv; xref=xref+vref*m.opt.timestep
        e=p-xref
        integ=integ+e*m.opt.timestep*(1 if mode=="C" else 0)
        F=Kp*e+Kv*(vref-vee)+Ki*integ
        tau=J.T@np.concatenate([F,[0,0,0,0]])+d.qfrc_bias[:6]
        d.qfrc_applied[:6]=tau; mujoco.mj_step(m,d)
    return float(np.linalg.norm(goal-np.array(d.site_xpos[site][:2]))*1000)

if __name__=="__main__":
    print(f"{'模式':>6}{'偏置':>7}{'误差mm':>9}")
    for mode,ki in [("A",0.0),("B",0.0),("C",800.0)]:
        for off in [-10,0,10]:
            print(f"{mode:>6}{off:7d}{run(mode,off,Ki=ki):9.3f}",flush=True)
