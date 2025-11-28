import serial
import struct
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import sys
from kalman import KalmanFilter

# Konfiguracja COM
SERIAL_PORT = '/dev/ttyUSB0' 
BAUD_RATE = 115200
DT = 0.04
HISTORY_LEN = 150

#Kalibracja magnetometru
MAG_OFFSET_X = 2709.0
MAG_OFFSET_Y = -796.5
MAG_OFFSET_Z = 762.5

MAG_SCALE_X = 0.987
MAG_SCALE_Y = 1.110
MAG_SCALE_Z = 0.921

#Konwersja jednostek
ACC_SENSITIVITY = 0.061 / 1000.0
GYRO_SENSITIVITY = 0.00875
MAG_SENSITIVITY = 0.14 / 1000.0

#Filtr Kalmana
A = np.array([
    [1, -DT],
    [0, 1]])
B = np.array([
     [DT],
     [0]])
C = np.array([[1, 0]])
D = np.array([[0]])
Q = np.array([
    [0.001, 0],
    [0, 0.003]])* DT
R_acc = np.array([[0.03]])
R_mag = np.array([[0.5]]) 

kf_roll = KalmanFilter(); kf_roll.set_state_model(A, B, C, D); kf_roll.set_covariances(Q, R_acc)

kf_pitch = KalmanFilter(); kf_pitch.set_state_model(A, B, C, D); kf_pitch.set_covariances(Q, R_acc)

kf_yaw = KalmanFilter(); kf_yaw.set_state_model(A, B, C, D); kf_yaw.set_covariances(Q, R_mag)

state_roll = np.array([[0.0], [0.0]]); P_roll = np.eye(2)
state_pitch = np.array([[0.0], [0.0]]); P_pitch = np.eye(2)
state_yaw = np.array([[0.0], [0.0]]); P_yaw = np.eye(2)

gyro_integ_roll = 0.0; gyro_integ_pitch = 0.0; gyro_integ_yaw = 0.0

#Bufory
x_data = list(range(HISTORY_LEN))
y_k_roll, y_k_pitch, y_k_yaw = [0]*HISTORY_LEN, [0]*HISTORY_LEN, [0]*HISTORY_LEN
y_a_roll, y_a_pitch, y_m_yaw = [0]*HISTORY_LEN, [0]*HISTORY_LEN, [0]*HISTORY_LEN
y_g_roll, y_g_pitch, y_g_yaw = [0]*HISTORY_LEN, [0]*HISTORY_LEN, [0]*HISTORY_LEN

#Łączność serial
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    ser.reset_input_buffer()
    print(f"Połączono z {SERIAL_PORT}")
except Exception as e:
    print(f"Błąd portu: {e}")
    sys.exit()

#Kostka
def get_cube_points():
    points = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                       [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * 0.8
    return points

cube_edges = [[0,1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4], [0,4], [1,5], [2,6], [3,7]]

#Wykres
fig = plt.figure(figsize=(16, 9))
gs = GridSpec(3, 2, width_ratios=[1, 1.5])

# wizualizacja 3D
ax3d = fig.add_subplot(gs[:, 0], projection='3d')
ax3d.set_title("Wizualizacja 3D")
ax3d.set_xlim([-1.5, 1.5]); ax3d.set_ylim([-1.5, 1.5]); ax3d.set_zlim([-1.5, 1.5])
ax3d.set_xlabel('X'); ax3d.set_ylabel('Y'); ax3d.set_zlabel('Z')
lines_cube = [ax3d.plot([], [], [], 'k-', lw=2)[0] for _ in range(12)]
axis_x, = ax3d.plot([], [], [], 'r-', lw=3)
axis_y, = ax3d.plot([], [], [], 'g-', lw=3)
axis_z, = ax3d.plot([], [], [], 'b-', lw=3)
text_info = ax3d.text2D(0.05, 0.95, "Init...", transform=ax3d.transAxes)

# Wykresy
ax_roll = fig.add_subplot(gs[0, 1]); ax_roll.set_title("ROLL"); ax_roll.set_ylim(-180, 180); ax_roll.grid(True)
lr_k, = ax_roll.plot(x_data, y_k_roll, 'r-', lw=2)
lr_a, = ax_roll.plot(x_data, y_a_roll, 'r--', alpha=0.4)
lr_g, = ax_roll.plot(x_data, y_g_roll, 'r:', alpha=0.8)

ax_pitch = fig.add_subplot(gs[1, 1]); ax_pitch.set_title("PITCH"); ax_pitch.set_ylim(-180, 180); ax_pitch.grid(True)
lp_k, = ax_pitch.plot(x_data, y_k_pitch, 'g-', lw=2)
lp_a, = ax_pitch.plot(x_data, y_a_pitch, 'g--', alpha=0.4)
lp_g, = ax_pitch.plot(x_data, y_g_pitch, 'g:', alpha=0.8)

ax_yaw = fig.add_subplot(gs[2, 1]); ax_yaw.set_title("YAW"); ax_yaw.set_ylim(0, 360); ax_yaw.grid(True)
ly_k, = ax_yaw.plot(x_data, y_k_yaw, 'b-', lw=2)
ly_m, = ax_yaw.plot(x_data, y_m_yaw, 'b--', alpha=0.4)
ly_g, = ax_yaw.plot(x_data, y_g_yaw, 'b:', alpha=0.8)

def get_rotation_matrix(r, p, y):
    phi, theta, psi = np.radians([r, p, y])
    Rx = np.array([[1, 0, 0], [0, np.cos(phi), -np.sin(phi)], [0, np.sin(phi), np.cos(phi)]])
    Ry = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

base_axes = np.eye(3) * 1.5 
base_cube = get_cube_points()

def update(frame):
    global state_roll, P_roll, state_pitch, P_pitch, state_yaw, P_yaw
    global gyro_integ_roll, gyro_integ_pitch, gyro_integ_yaw
    
    while ser.in_waiting >= 20:
        if ser.read(1) == b'\xAA':
            if ser.read(1) == b'\xBB':
                data = ser.read(18)
                try:
                    unpacked = struct.unpack('<hhhhhhhhh', data)
                    
                    # Pobranie surowych danych
                    raw_ax, raw_ay, raw_az = unpacked[0], unpacked[1], unpacked[2]
                    raw_gx, raw_gy, raw_gz = unpacked[3], unpacked[4], unpacked[5]
                    raw_mx, raw_my, raw_mz = unpacked[6], unpacked[7], unpacked[8]

                    # mapowanie osi
                    ax_g = raw_ax * ACC_SENSITIVITY
                    ay_g = -raw_ay * ACC_SENSITIVITY
                    az_g = raw_az * ACC_SENSITIVITY

                  
                    gx_dps = raw_gx * GYRO_SENSITIVITY 
                    gy_dps = -raw_gy * GYRO_SENSITIVITY
                    gz_dps = raw_gz * GYRO_SENSITIVITY


                    mx_mapped = raw_mx
                    my_mapped = -raw_my
                    mz_mapped = raw_mz

                    # Kalibracja magnetometru
                    mx_cal = (mx_mapped - MAG_OFFSET_X) * MAG_SCALE_X
                    my_cal = (my_mapped - MAG_OFFSET_Y) * MAG_SCALE_Y
                    mz_cal = (mz_mapped - MAG_OFFSET_Z) * MAG_SCALE_Z

                    # Konwersja Mag na jednostki (Gauss)
                    mx_G = mx_cal * MAG_SENSITIVITY
                    my_G = -my_cal * MAG_SENSITIVITY 
                    mz_G = mz_cal * MAG_SENSITIVITY

                    # Całkowanie Gyro
                    gyro_integ_roll += gx_dps * DT
                    gyro_integ_pitch += gy_dps * DT
                    gyro_integ_yaw += gz_dps * DT

                    # Obliczanie kątów z akcelerometru
                    phi = np.arctan2(ay_g, az_g)
                    theta = np.arctan2(-ax_g, np.sqrt(ay_g**2 + az_g**2))
                    
                    roll_acc = np.degrees(phi)
                    pitch_acc = np.degrees(theta)

                    # Kompensacja Tilt dla kompasu
                    
                    sin_phi = -np.sin(phi) 
                    cos_phi = np.cos(phi)
                    sin_theta = -np.sin(theta)
                    cos_theta = np.cos(theta)

                    X_h = mx_G * cos_theta + my_G * sin_theta * sin_phi + mz_G * sin_theta * cos_phi
                    Y_h = my_G * cos_phi - mz_G * sin_phi
                    
                    yaw_mag = np.degrees(np.arctan2(-Y_h, X_h))

                    # Filtr Kalmana
                    x_pri, P_pri = kf_roll.predict(state_roll, P_roll, np.array([[gx_dps]]))
                    state_roll, P_roll = kf_roll.update(x_pri, P_pri, np.array([[roll_acc]]), np.array([[gx_dps]]))
                    
                    x_pri, P_pri = kf_pitch.predict(state_pitch, P_pitch, np.array([[gy_dps]]))
                    state_pitch, P_pitch = kf_pitch.update(x_pri, P_pri, np.array([[pitch_acc]]), np.array([[gy_dps]]))
                    
                    # Obsługa zawijania kąta Yaw (0-360)
                    u_yaw = np.array([[gz_dps]])
                    curr_yaw = state_yaw[0, 0]
                    diff = yaw_mag - curr_yaw
                    if diff > 180: yaw_mag -= 360
                    elif diff < -180: yaw_mag += 360
                    
                    x_pri, P_pri = kf_yaw.predict(state_yaw, P_yaw, u_yaw)
                    state_yaw, P_yaw = kf_yaw.update(x_pri, P_pri, np.array([[yaw_mag]]), u_yaw)

                    # Aktualizacja buforów
                    y_k_roll.append(state_roll[0,0]); y_k_roll.pop(0)
                    y_k_pitch.append(state_pitch[0,0]); y_k_pitch.pop(0)
                    y_k_yaw.append(state_yaw[0,0] % 360); y_k_yaw.pop(0)
                    
                    y_a_roll.append(roll_acc); y_a_roll.pop(0)
                    y_a_pitch.append(pitch_acc); y_a_pitch.pop(0)
                    y_m_yaw.append(yaw_mag % 360); y_m_yaw.pop(0)

                    y_g_roll.append(gyro_integ_roll); y_g_roll.pop(0)
                    y_g_pitch.append(gyro_integ_pitch); y_g_pitch.pop(0)
                    y_g_yaw.append(gyro_integ_yaw % 360); y_g_yaw.pop(0)

                except Exception:
                    pass

    # Aktualizacja wizualizacji
    r = state_roll[0,0]; p = state_pitch[0,0]; y = state_yaw[0,0] % 360
    R = get_rotation_matrix(r, p, y)
    rot = (R @ base_axes.T).T
    rot_cube = (R @ base_cube.T).T

    for i, edge in enumerate(cube_edges):
        p1 = rot_cube[edge[0]]; p2 = rot_cube[edge[1]]
        lines_cube[i].set_data([p1[0], p2[0]], [p1[1], p2[1]])
        lines_cube[i].set_3d_properties([p1[2], p2[2]])

    axis_x.set_data([0, rot[0,0]], [0, rot[0,1]]); axis_x.set_3d_properties([0, rot[0,2]])
    axis_y.set_data([0, rot[1,0]], [0, rot[1,1]]); axis_y.set_3d_properties([0, rot[1,2]])
    axis_z.set_data([0, rot[2,0]], [0, rot[2,1]]); axis_z.set_3d_properties([0, rot[2,2]])
    text_info.set_text(f"R: {r:.1f}\nP: {p:.1f}\nY: {y:.1f}")

    lr_k.set_ydata(y_k_roll); lr_a.set_ydata(y_a_roll); lr_g.set_ydata(y_g_roll)
    lp_k.set_ydata(y_k_pitch); lp_a.set_ydata(y_a_pitch); lp_g.set_ydata(y_g_pitch)
    ly_k.set_ydata(y_k_yaw); ly_m.set_ydata(y_m_yaw); ly_g.set_ydata(y_g_yaw)

    return lines_cube + [axis_x, axis_y, axis_z, text_info, lr_k, lr_a, lr_g, lp_k, lp_a, lp_g, ly_k, ly_m, ly_g]

ani = FuncAnimation(fig, update, interval=40, blit=False, cache_frame_data=False)
plt.tight_layout()
plt.show()
ser.close()