"""UR10e + 任务空间场：逆动力学力矩控制

- 位置执行器增益置零，改用 qfrc_applied 施加关节力矩
- tau = qfrc_bias(重力/科氏补偿) + J^T F_task - Kd*qvel
"""
import numpy as np, mujoco, math, sys
sys.path.insert(0,"/mnt/backup/qingque_tbc")
from ur10e_scene import load, ik, X0
A,B=0.10,0.08; C=math.sqrt(A*A-B*B)

def ellipse_force(d, gain=200.0):
    r=math.sqrt((d[0]/A)**2+(d[1]/B)**2)
    if r<=1.0: return np.zeros(2)
    n=np.array([d[0]/(A*A), d[1]/(B*B)]); n/=np.linalg.norm(n)
    return -gain*(r-1.0)*n

def run(use_field=True, phi_deg=0.0, v0=0.30, tmax=3.0, kd=30.0):
    m,d=load(0.0)
    m.actuator_gainprm[:,0]=0; m.actuator_biasprm[:,:3]=0
    q0,_=ik(m,d,(X0-0.098,0.0,0.20),zdir=(0,0,-1),restarts=4)
    d.qpos[:6]=q0; mujoco.mj_forward(m,d)
    site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"tool_tip_site")
    jac=np.zeros((3,m.nv)); mujoco.mj_jacSite(m,d,jac,None,site)
    vdir=np.array([math.cos(math.radians(phi_deg)),math.sin(math.radians(phi_deg)),0.0])*v0
    d.qvel[:6]=np.linalg.pinv(jac[:,:6])@vdir
    f1=np.array([X0-0.098,0.0]); f2=f1+np.array([2*C,0.0])
    jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
    for _ in range(int(tmax/m.opt.timestep)):
        mujoco.mj_forward(m,d)
        p=np.array(d.site_xpos[site][:2])
        v=np.array(d.qvel[:6])
        mujoco.mj_jacSite(m,d,jp,jr,site)
        J=np.vstack([jp[:,:6],jr[:,:6]])
        F=np.zeros(6)
        if use_field:
            F[:2]+=ellipse_force(p-f1)*0.02
            if np.linalg.norm(p-f2)<0.002: F[:2]+=-40.0*(p-f2)-5.0*J[:2,:6]@v
        F[:2]+= -2.0*(J[:2,:6]@v)
        tau=J.T@F - kd*v
        d.qfrc_applied[:6]=tau
        mujoco.mj_step(m,d)
    p=np.array(d.site_xpos[site][:2])
    return float(np.linalg.norm(p-f2)*1000)

if __name__=="__main__":
    for phi in [-20,0,20]:
        a=run(False,phi); b=run(True,phi)
        print(f"phi={phi:3d}: 无场 {a:8.1f}mm  有场 {b:8.1f}mm", flush=True)
