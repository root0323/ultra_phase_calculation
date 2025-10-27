# 2D 초음파 위상배열 (상대거리 기준 위상, pTE 없음, Vpp→Vrms 자동, Rx=1MΩ 고정)
# 단위: 좌표/간격=mm, 온도=°C

import math, numpy as np

# ===== 고정 실험 파라미터 =====
FREQ_HZ    = 40_000.0   # 주파수
DIAM_MM    = 10.0       # 송신기 지름
RADIUS_M   = (DIAM_MM/2) * 1e-3  # [m]
SPACING_MM = 10.0       # 송신기간 간격
N_ELEMS    = 4          # 송신기 개수(항상 4)
R_LOAD_OHM = 1_000_000  # 수신기(오실로스코프) 입력 임피던스 = 1 MΩ (표시용)

# ===== 환경/기본 함수 =====
def c_air(Tc): return 331.3 + 0.606*Tc
def rho_air(Tc): return 101325/(287.058*(Tc+273.15))
def vpp_to_vrms(Vpp): return Vpp/(2*np.sqrt(2))  # 정현파 가정

# J1 근사 (SciPy 없이)
def j1(x):
    x=np.asarray(x,float); ax=np.abs(x); y=np.zeros_like(x)
    m=ax<8
    if m.any():
        xm=x[m]; z=xm*xm
        r=(7.236e10+z*(-7.895e9)+z*(2.424e8)+z*(-2.973e6)+z*(1.570e4)+z*(-3.016e1))
        s=(1.447e11+z*(2.300e9)+z*(1.858e7)+z*(9.945e4)+z*(3.770e2)+z*0)
        y[m]=xm*r/s
    m=~m
    if m.any():
        xm=x[m]; axm=ax[m]; z=8/axm; zz=z*z; xx=axm-3*np.pi/4
        p=1+zz*(-1.099e-3+zz*(2.735e-5+zz*(-2.073e-6+zz*2.094e-7)))
        q=(-1.562e-2+zz*(1.430e-4+zz*(-6.911e-6+zz*(7.621e-7-zz*9.349e-8))))
        y[m]=np.sqrt(2/(np.pi*axm))*(p*np.cos(xx)-z*q*np.sin(xx))*np.sign(xm)
    return y

def D_piston(k,a,theta):
    x=k*a*np.sin(theta); out=np.ones_like(x)
    nz=np.abs(x)>1e-9; out[nz]=2*j1(x[nz])/x[nz]
    return out

# ===== 핵심 계산 =====
def run_2d(T_c, target_xy_mm, Vpp_tx_per_channel, R_tx_ohm):
    """
    T_c: 실험실 온도[°C]
    target_xy_mm: 목표 (x_mm, y_mm) — z=0 가정
    Vpp_tx_per_channel: 채널당 구동 Vpp(정현파)
    R_tx_ohm: 채널당 송신기(출력단) 임피던스[Ω] (예: 50Ω)
    """
    # 매질 상수
    c   = c_air(T_c)
    rho = rho_air(T_c)
    k   = 2*np.pi*FREQ_HZ/c

    # 배열 좌표(선형, x축 방향, y=0)
    elem_xy_mm = [(i*SPACING_MM, 0.0) for i in range(N_ELEMS)]
    x0, y0 = target_xy_mm

    # --- [수정 포인트] 상대거리 기준 위상 ---
    # r_i: 목표점까지의 거리(각 소자) [m], r0: 참조소자(0번)의 거리
    r_i_m = [math.hypot(x0-xi, y0-yi)*1e-3 for xi,yi in elem_xy_mm]
    r0 = r_i_m[0]
    # φ_i = -k * (r_i - r0)   ← 상대거리 기준(공통상수 제거) → 첫 번째 코드와 위상차 일치
    phi_focus = (-k*(np.array(r_i_m) - r0)) % (2*np.pi)
    phi_zero  = np.zeros_like(phi_focus)

    # 음압 합산(평면 z=0 → θ=90° 동일 가정)
    A = np.pi*RADIUS_M**2
    D_const = D_piston(k, RADIUS_M, np.array([np.pi/2]))[0]

    def p_sum(phases):
        p = 0+0j
        for (xi,yi),phi in zip(elem_xy_mm, phases):
            dx,dy = (x0-xi)*1e-3, (y0-yi)*1e-3
            r = math.hypot(dx,dy)
            if r==0: r=1e-9
            p += A*D_const*np.exp(1j*(k*r+phi))/r
        return p

    p0, pf = p_sum(phi_zero), p_sum(phi_focus)
    I0 = abs(p0)**2/(2*rho*c); If = abs(pf)**2/(2*rho*c)
    intensity_ratio = If/I0
    voltage_ratio   = abs(pf)/abs(p0)   # V ∝ |p|

    # 전원측 입력 전력 (정현파)
    Vrms_ch   = vpp_to_vrms(Vpp_tx_per_channel)
    P_in_ch   = (Vrms_ch**2)/R_tx_ohm
    P_in_total= P_in_ch * N_ELEMS

    return {
        "음속(m/s)": c, "공기밀도(kg/m^3)": rho, "파수(rad/m)": k,
        "송신기좌표(mm)": elem_xy_mm, "목표좌표(mm)": (x0, y0),
        "위상조정(도)": np.round(np.degrees(phi_focus), 2),
        "세기비(포커싱/위상0)": float(intensity_ratio),
        "전압비(포커싱/위상0)": float(voltage_ratio),
        "채널당_Vrms(V)": float(Vrms_ch),
        "채널당_입력전력(W)": float(P_in_ch),
        "총_입력전력(W)": float(P_in_total),
        "수신기_입력임피던스(Ω)": R_LOAD_OHM,  # 1 MΩ (표시용)
    }

# ===== 실행 =====
if __name__=="__main__":
    print("=== 2D 초음파 위상배열 계산기 (상대거리 위상, Vpp→Vrms 자동, Rx=1MΩ) ===")
    T   = float(input("실험실 온도(°C): ").strip())
    tx  = float(input("목표 x(mm): ").strip())
    ty  = float(input("목표 y(mm): ").strip())
    Vpp = float(input("채널당 구동 전압 Vpp(V): ").strip())
    Rtx = float(input("채널당 송신기 임피던스(Ω) (예: 50): ").strip())

    res = run_2d(T, (tx,ty), Vpp, Rtx)
    print("\n— 결과 —")
    for k,v in res.items():
        print(f"{k}: {v}")