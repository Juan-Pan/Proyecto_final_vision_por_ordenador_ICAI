import cv2
import numpy as np
import copy
import pickle
import os
from game import play_brick_breaker

def show_menu():
    print("===== MENÚ =====")
    print("1. Configurar sistema de seguridad")
    print("2. Iniciar sistema propuesto tras contraseña")
    print("3. Salir")
    print("================")

def show_image(img, img_name):
    cv2.imshow(img_name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def get_chessboard_points(chessboard_shape, dx, dy):
    rols, cols = chessboard_shape
    matrix = [(np.float32(i*dx), np.float32(j*dy), np.float32(0)) for j in range(cols) for i in range(rols)]
    return np.array(matrix)

def calibrate_camera(paths, show=False):
    imgs = [cv2.imread(path) for path in paths]
    imgs_gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]

    corners = [cv2.findChessboardCorners(img, (7,7)) for img in imgs_gray]
    corners_copy = copy.deepcopy(corners)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.01)
    corners_refined = [cv2.cornerSubPix(img, corner[1], (7, 7), (-1, -1), criteria) if corner[0] else [] for img, corner in zip(imgs_gray, corners_copy)]

    imgs_copy = copy.deepcopy(imgs)
    imgs_copy = [img for img,corner in zip(imgs_copy,corners) if corner[0]]
    corners_refined = [corner_refined for corner_refined,corner in zip(corners_refined,corners) if corner[0]]

    if show:
        imgs_corners = [cv2.drawChessboardCorners(img, (7,7), corner_refined, True) for img, corner_refined in zip(imgs_copy, corners_refined)]
        [show_image(img_corners, "Esquinas") for img_corners in imgs_corners]

    chessboard_points = [get_chessboard_points((7,7), 15, 15) for _ in range(len(imgs_copy))]

    rms, intrinsics, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(chessboard_points, corners_refined, (500, 500), None, None)

    # Obtain extrinsics
    extrinsics = list(map(lambda rvec, tvec: np.hstack((cv2.Rodrigues(rvec)[0], tvec)), rvecs, tvecs))
    
    return intrinsics, extrinsics, dist_coeffs, rms

def undistort_image(img, K, dist_coeffs, alpha=0.0):
    h, w = img.shape[:2]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (w, h), alpha, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(K, dist_coeffs, None, newK, (w, h), cv2.CV_16SC2)
    undist = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    x, y, rw, rh = roi
    if rw > 0 and rh > 0:
        undist = undist[y:y+rh, x:x+rw]
    return undist, newK, roi

def get_keypoints(img, show=False):
    # Create a SIFT detector object
    sift = cv2.SIFT_create()

    # Detect keypoints and compute descriptors
    keypoints, descriptors = sift.detectAndCompute(img, None) 
    
    if show:
        img_with_keypoints = cv2.drawKeypoints(img, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS) 
        show_image(img_with_keypoints, "Keypoints")

    return keypoints, descriptors

def serialize_keypoints(kps):
    out = []
    for kp in kps:
        out.append((kp.pt, kp.size, kp.angle, kp.response, kp.octave, kp.class_id))
    return out

def deserialize_keypoints(kp_list):
    kps = []
    for pt, size, angle, response, octave, class_id in kp_list:
        x, y = float(pt[0]), float(pt[1])
        kp = cv2.KeyPoint(x=x, y=y, size=float(size), angle=float(angle),
                          response=float(response), octave=int(octave), class_id=int(class_id))
        kps.append(kp)
    return kps

def save_features_pickle(path, keypoints, descriptors):
    kp_serial = serialize_keypoints(keypoints)
    with open(path, 'wb') as f:
        pickle.dump({'keypoints': kp_serial, 'descriptors': descriptors}, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_features_pickle(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    kps = deserialize_keypoints(data['keypoints'])
    des = data['descriptors']
    return kps, des

def set_security_pattern(password):
    i = 0
    for frame in password:
        keypoints, descriptors = get_keypoints(frame)
        save_features_pickle(f"data/security_keypoints/security_keypoints_{i}.pkl", keypoints, descriptors)
        i += 1

def check_password(frames):
    keypoints_paths = []
    for i in range(4):
        keypoints_paths.append(f"data/security_keypoints/security_keypoints_{i}.pkl")

    keypoints_exist = True
    for keypoints_path in keypoints_paths:
        if not os.path.exists(keypoints_path):
            keypoints_exist = False
    
    if not keypoints_exist:
        print("No se encuentra ninguna contraseña configurada")
        return False

    keypoints_password, descriptors_password = [],[]
    for keypoint_path in keypoints_paths:
        keypoint, descriptor = load_features_pickle(keypoint_path)
        keypoints_password.append(keypoint)
        descriptors_password.append(descriptor)

    keypoints_frames, descriptors_frames = [],[] 
    for frame in frames:
        keypoint, descriptor = get_keypoints(frame)
        keypoints_frames.append(keypoint)
        descriptors_frames.append(descriptor)

    LOWE_RATIO = 0.6             
    MIN_MATCHES_ABS = 40          
    MIN_MATCH_RATIO = 0.2
    NORM = cv2.NORM_L2

    for d_frame,d_pass in zip(descriptors_frames, descriptors_password):
        bf = cv2.BFMatcher(NORM, crossCheck=False)
        matches = bf.knnMatch(d_frame, d_pass, k=2)

        good = []
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < LOWE_RATIO * n.distance:
                good.append(m)

        good_count = len(good)
        denom = max(1, min(len(d_frame), len(d_pass)))
        good_ratio = good_count / denom

        if not (good_count >= MIN_MATCHES_ABS or good_ratio >= MIN_MATCH_RATIO):
            return False
        
    return True

def show_video(camera_index, width=1280, height=720):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open the camera (index {camera_index}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    window_name = "Live Camera - press 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # resizable window

    show_menu()
    password = []
    frames = []
    blocked = True

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No frame received (the camera may have been disconnected).")
                break

            # Display the frame
            cv2.imshow(window_name, frame)

            # Wait 1 ms for a key; exit with '3' or ESC
            key = cv2.waitKey(1) & 0xFF
            if key == ord('3') or key == 27:
                break

            elif key == ord("1"):
                print("Coloque sucesivamente los escudos en la cámara pulsando \"s\"")

            elif key == ord("s"):
                password.append(frame)

                if len(password) == 4:
                    set_security_pattern(password)
                    print("Contraseña establecida")

            elif key == ord("2"):
                print("Introduzca la contraseña paso a paso pulsando \"c\"")

            elif key == ord("c"):
                frames.append(frame)

                if len(frames) == 4:
                    blocked = not check_password(frames)
                    if not blocked:
                        print("Sistema desbloqueado - Iniciando Brick Breaker...")
                        blocked = play_brick_breaker(cap, window_name)
                        frames = []  # Resetear frames para poder volver a jugar
                    else:
                        print("Contraseña incorrecta")
                        frames = []  # Resetear frames para intentar de nuevo

            # No hacer nada si está bloqueado (el juego se ejecuta dentro de play_brick_breaker)
                
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()