import math
import os
import random
import time
import cv2
from cv_bridge import CvBridge
from ultralytics import YOLO
import numpy as np

CLASS_FOR_RING = {"occluted_rings": 0, "whole_rings": 1}
CLASS_FOR_LYING_TUBES = {"occluted_tubes": 0, "whole_tubes": 1}
class TubeDetectorNode:
    def __init__(self):
        self.fx_c = None
        self.fy_c = None
        self.cx_c = None
        self.cy_c = None
        self.c_width = None
        self.c_height = None

        self.fx_d = None
        self.fy_d = None
        self.cx_d = None
        self.cy_d = None
        # self.d_width = None
        # self.d_height = None

        self.color_initialized = False
        self.depth_initialized = False

        # self.R_cd = np.eye(3)
        # self.T_cd = np.array([0.02750, 0.00961, 0.0])

        self.R_ce = np.eye(3)
        self.T_ce = np.array([0.0, 0.05639, -0.00305])
    
        self.bridge = CvBridge()
        self.model_1 = YOLO('./models/best_yolov8_standing_tubes.pt') # YOLO('./models/best_yolov8_rings_3.pt')
        self.model_1.conf = 0.9
        self.model_2 = YOLO('./models/best_yolov8_lying_tubes.pt')
        self.model_2.conf = 0.9

        self.color = None
        self.depth = None

        self.go_ahead = False
        self.re_focus_time_length = 2.0 # seconds
        self.safety_radius = 0.10

    def process_color_info_msg(self, color_info_msg):
        if self.fx_c is not None and self.fy_c is not None and \
           self.cx_c is not None and self.cy_c is not None and \
           self.c_width is not None and self.c_height is not None:
            self.color_initialized = True
        else:
            self.fx_c = color_info_msg.K[0]
            self.fy_c = color_info_msg.K[4]
            self.cx_c = color_info_msg.K[2]
            self.cy_c = color_info_msg.K[5]
            self.c_width = color_info_msg.width
            self.c_height = color_info_msg.height
    
    def process_depth_info_msg(self, depth_info_msg):
        if self.fx_d is not None and self.fy_d is not None and \
           self.cx_d is not None and self.cy_d is not None:
            self.depth_initialized = True
        else:
            self.fx_d = depth_info_msg.K[0]
            self.fy_d = depth_info_msg.K[4]
            self.cx_d = depth_info_msg.K[2]
            self.cy_d = depth_info_msg.K[5]
            # self.d_width = depth_info_msg.width
            # self.d_height = depth_info_msg.height

    def is_initialized(self):
        print(f"Color initialized: {self.color_initialized}, Depth initialized: {self.depth_initialized}")
        return self.color_initialized and self.depth_initialized

    def process_msg(self, color_msg, depth_msg):
        self.color = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
        self.depth = self.bridge.imgmsg_to_cv2(depth_msg, '16UC1').astype(np.float32) / 1000.0
    
    # def get_3D_coordinates(self, depth_list: list, x: int, y: int):
    #     x_in_mm = x * (self.cx_c / (self.c_width / 2))
    #     y_in_mm = y * (self.cy_c / (self.c_height / 2))
    #     x_c_in_mm = (x_in_mm - self.cx_c) / self.fx_c
    #     y_c_in_mm = (y_in_mm - self.cy_c) / self.fy_c
    #     normalized_direction_color = np.array([x_c_in_mm, y_c_in_mm, 1.0])
    #     normalized_direction_depth = normalized_direction_color @ self.R_cd
    #     x_depth_in_mm = self.fx_d * (normalized_direction_depth[0] / normalized_direction_depth[2]) + self.cx_d
    #     y_depth_in_mm = self.fy_d * (normalized_direction_depth[1] / normalized_direction_depth[2]) + self.cy_d
    #     x_depth = int(round(x_depth_in_mm / (self.cx_d / (self.d_width / 2))))
    #     y_depth = int(round(y_depth_in_mm / (self.cy_d / (self.d_height / 2))))
    #     for i in range(len(depth_list)): 
    #         x_min = max(x_depth - 3, 0)
    #         x_max = min(x_depth + 3, depth_list[i].shape[1])
    #         y_min = max(y_depth - 3, 0)
    #         y_max = min(y_depth + 3, depth_list[i].shape[0])
    #         patch = depth_list[i][y_min:y_max, x_min:x_max]
    #         ave_Z = np.mean(patch[patch > 0])
    #         if not np.isnan(ave_Z):
    #             break
    #     print(f"Pixel in color image: ({x}, {y}) → Depth pixel: ({x_depth}, {y_depth}) with average depth: {ave_Z} m")
    #     print(f"Pixel in color image with unit milimeter: ({x_in_mm}, {y_in_mm}) → Depth pixel with unit milimeter: ({x_depth_in_mm}, {y_depth_in_mm}) with average depth: {ave_Z} m")
    #     X = ((self.cx_c - x_in_mm) / self.fx_c) * ave_Z 
    #     Y = ((self.cy_c - y_in_mm) / self.fy_c) * ave_Z
    #     # Convert to end effector coordinate system
    #     print("keypoint-on-tube coordinates under (color camera coordinate system == end effector coordinate system) respect to color camera:", np.array([X, Y, ave_Z]))
    #     coordinates = np.array([X, Y, ave_Z]) @ self.R_ce + self.T_ce
    #     return coordinates, x_depth, y_depth, ave_Z
    
    def quat_to_rotm(self, q: np.ndarray):
        # q = [qx, qy, qz, qw]
        qx, qy, qz, qw = q
        xx, yy, zz = qx*qx, qy*qy, qz*qz
        xy, xz, yz = qx*qy, qx*qz, qy*qz
        wx, wy, wz = qw*qx, qw*qy, qw*qz

        R = np.array([
            [1-2*(yy+zz),   2*(xy - wz),  2*(xz + wy)],
            [2*(xy + wz), 1-2*(xx+zz),    2*(yz - wx)],
            [2*(xz - wy),   2*(yz + wx), 1-2*(xx+yy)]
        ])
        return R
    

    def caculate_depth(self, seg_mask_list: np.ndarray, obb_list: np.ndarray, depth_list: list, color_vis: np.ndarray, depth_vis: np.ndarray, short_depth: float = 0.64, long_depth: float = 0.44):
        location_map = {}
        seq = 0
        if len(seg_mask_list) != 0:
            for poly in seg_mask_list:
                ys = poly[:,1]
                xs = poly[:,0]
                top_color = ys.min()
                bottom_color = ys.max()
                left_color = xs.min()
                right_color = xs.max()
                center_x = int(left_color + (right_color - left_color) // 2)
                center_y = int(top_color + (bottom_color - top_color) // 2)
                
                if (center_x > 404 and center_x <= self.c_width) and (center_y > 0 and center_y <= self.c_height):
                    
                    pts = poly.reshape((-1, 1, 2)).astype(np.int32)
                    mask = np.zeros(depth_list[0].shape, dtype=np.uint8)
                    cv2.fillPoly(mask, [pts], 255)
                    interest_depth_vals_along_time_span = [depth[mask == 255] for depth in depth_list]
                    valid_interest_depth_vals_along_time_span = [interest_depth_vals[interest_depth_vals > 0] for interest_depth_vals in interest_depth_vals_along_time_span]
                    depth_min_along_time_span = [valid_interest_depth_vals.min() for valid_interest_depth_vals in valid_interest_depth_vals_along_time_span]
                    depth_candidate_along_time_span = [valid_interest_depth_vals[np.isclose(valid_interest_depth_vals, depth_min, atol=0.02, rtol=0)] for valid_interest_depth_vals, depth_min in zip(valid_interest_depth_vals_along_time_span, depth_min_along_time_span)]
                    true_depth = min([np.mean(depth_candidate) for depth_candidate in depth_candidate_along_time_span])
                    if np.isclose(true_depth, short_depth, atol=0.06, rtol=0):
                        name = "short"
                    elif np.isclose(true_depth, long_depth, atol=0.07, rtol=0):
                        name = "long"
                    else:
                        name = "short"
                        true_depth = short_depth
                    
                    X = ((self.cx_c - center_x) / self.fx_c) * true_depth 
                    Y = ((self.cy_c - center_y) / self.fy_c) * true_depth
                    
                    coordinates = np.array([X, Y, true_depth]) @ self.R_ce + self.T_ce
                    
                    location_map.update({(coordinates[0], coordinates[1], coordinates[2]): ["stand", true_depth, pts, name, seq, 0]})
                    
                    # visualization
                    cv2.polylines(color_vis,[pts],isClosed=True,color=(0, 255, 0),thickness=2)
                    cv2.circle(color_vis, (center_x, center_y), 5, (0, 0, 255), thickness=-1)
                    cv2.polylines(depth_vis,[pts],isClosed=True,color=(0, 255, 0),thickness=2)
                    cv2.circle(depth_vis, (center_x, center_y), 5, (0, 0, 255), thickness=-1)
                    cv2.putText(depth_vis, f"{true_depth:.2f}m", (center_x+10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
                    if name == "short":
                        cv2.putText(color_vis, f"NUM: {seq}, Short: {true_depth:.2f}m", (center_x+10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                        # cv2.putText(color_vis, f"{seq}", (center_x-10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    elif name == "long":
                        cv2.putText(color_vis, f"NUM: {seq}, Long: {true_depth:.2f}m", (center_x+10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,0,0), 2)
                        # cv2.putText(color_vis, f"{seq}", (center_x-10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    seq += 1
        if len(obb_list) != 0:
            #### TODO ###
            for obb in obb_list:
                poly = obb[:8].reshape((4, 2))
                pts = poly.reshape((-1, 1, 2)).astype(np.int32)
                mask = np.zeros(depth_list[0].shape, dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                interest_depth_vals_along_time_span = [depth[mask == 255] for depth in depth_list]
                valid_interest_depth_vals_along_time_span = [interest_depth_vals[interest_depth_vals > 0] for interest_depth_vals in interest_depth_vals_along_time_span]
                depth_min_along_time_span = [valid_interest_depth_vals.min() for valid_interest_depth_vals in valid_interest_depth_vals_along_time_span]
                depth_candidate_along_time_span = [valid_interest_depth_vals[np.isclose(valid_interest_depth_vals, depth_min, atol=0.02, rtol=0)] for valid_interest_depth_vals, depth_min in zip(valid_interest_depth_vals_along_time_span, depth_min_along_time_span)]
                true_depth = min([np.mean(depth_candidate) for depth_candidate in depth_candidate_along_time_span])
                
                top_left_x = ((self.cx_c - poly[0, 0]) / self.fx_c) * true_depth 
                top_left_y = ((self.cy_c - poly[0, 1]) / self.fy_c) * true_depth
                top_right_x = ((self.cx_c - poly[1, 0]) / self.fx_c) * true_depth 
                top_right_y = ((self.cy_c - poly[1, 1]) / self.fy_c) * true_depth
                bottom_right_x = ((self.cx_c - poly[2, 0]) / self.fx_c) * true_depth
                bottom_right_y = ((self.cy_c - poly[2, 1]) / self.fy_c) * true_depth

                side_1 = np.sqrt((top_right_x - top_left_x)**2 + (top_right_y - top_left_y)**2)
                side_2 = np.sqrt((bottom_right_x - top_right_x)**2 + (bottom_right_y - top_right_y)**2)

                top_edge_vector = np.array([top_right_x - top_left_x, top_right_y - top_left_y])
                right_edge_vector = np.array([bottom_right_x - top_right_x, bottom_right_y - top_right_y])
                if side_1 >= side_2:
                    long_vec = top_edge_vector
                    longest_side = side_1
                else:
                    long_vec = right_edge_vector
                    longest_side = side_2

                theta = np.pi - np.arctan2(long_vec[1], long_vec[0])
                
                if np.isclose(longest_side, 0.15, atol=0.04, rtol=0):
                    name = "short"
                elif np.isclose(longest_side, 0.35, atol=0.04, rtol=0):
                    name = "long"
                else:
                    name = "undefined"
                
                X = ((self.cx_c - round(obb[8])) / self.fx_c) * true_depth 
                Y = ((self.cy_c - round(obb[9])) / self.fy_c) * true_depth 
                coordinates = np.array([X, Y, true_depth]) @ self.R_ce + self.T_ce

                location_map.update({(coordinates[0], coordinates[1], coordinates[2]): ["lying", true_depth, pts, name, seq, theta]})

                # visualization
                cv2.polylines(color_vis,[pts],isClosed=True,color=(0, 255, 0),thickness=2)
                cv2.circle(color_vis, (round(obb[8]), round(obb[9])), 5, (0, 0, 255), thickness=-1)
                cv2.polylines(depth_vis,[pts],isClosed=True,color=(0, 255, 0),thickness=2)
                cv2.circle(depth_vis, (round(obb[8]), round(obb[9])), 5, (0, 0, 255), thickness=-1)
                cv2.putText(depth_vis, f"{true_depth:.2f}m", (round(obb[8])+10,round(obb[9])-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
                if name == "short":
                    cv2.putText(color_vis, f"NUM: {seq}, Short_length: {longest_side:.2f}m, Deg: {np.degrees(theta):.2f}", (round(obb[8])+10,round(obb[9])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                    # cv2.putText(color_vis, f"{seq}", (center_x-10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                elif name == "long":
                    cv2.putText(color_vis, f"NUM: {seq}, Long_length: {longest_side:.2f}m, Deg: {np.degrees(theta):.2f}", (round(obb[8])+10,round(obb[9])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
                    # cv2.putText(color_vis, f"{seq}", (center_x-10,center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                seq += 1

   
        fname = os.path.join('images',f"image_color.jpg")
        cv2.imwrite(fname, color_vis)
        fname = os.path.join('images',f"image_depth.jpg")
        cv2.imwrite(fname, depth_vis)

        if location_map == {}:
            location_map = None
        return location_map

    def safety_check(self, intent_coor: np.ndarray, intent_name: str, intent_pose: str, intent_seq: int, location_map: dict):
        # Check if the intended coordinates are in the location map
        ix, iy = intent_coor[0] + 0.05, intent_coor[1] + 0.00
        collisions = []
        not_collided = False
        for coord, (pose, _, _, name, seq, _) in location_map.items():
            x, y = coord[0], coord[1]
            dist = np.sqrt((x - ix)**2 + (y - iy)**2)
            if seq != intent_seq:
                print("dist:", dist, "safety radius:", self.safety_radius, "coord:", coord, "name:", name, "seq:", seq)
                if dist <= self.safety_radius:
                    collisions.append((coord, seq, pose, name))
        if len(collisions) == 0:
            not_collided = True
        else:
            if intent_name == "long" and intent_pose == "stand":
                not_collided = np.all([name == "short" for _, _, _, name in collisions])
            else:
                not_collided = False
        return not_collided  # truth of No collision

    def euler_zyx_to_quaternion(self, roll, pitch, yaw):
        c1 = np.cos(yaw / 2)
        s1 = np.sin(yaw / 2)
        c2 = np.cos(pitch / 2)
        s2 = np.sin(pitch / 2)
        c3 = np.cos(roll / 2)
        s3 = np.sin(roll / 2)

        w = c1 * c2 * c3 + s1 * s2 * s3
        x = c1 * c2 * s3 - s1 * s2 * c3
        y = c1 * s2 * c3 + s1 * c2 * s3
        z = s1 * c2 * c3 - c1 * s2 * s3

        return np.array([w, x, y, z])

    def locate_tubes(self, curr_coor: list, label: str):
        pose = "undefined"
        if self.color is not None and self.depth is not None:
            depth_list = []
            print("Start to detect tubes.")
            end = time.time() + self.re_focus_time_length
            while time.time() < end:
                depth_list.append(self.depth.copy())
                time.sleep(0.05)

            print("passed re-focus time length, start to detect tubes.")
            
            color_vis = self.color.copy()
            depth_u8 = (cv2.normalize(depth_list[-1], None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
            
            # vertical_orientation = view_coor[3:]
            curr_quat = np.append(curr_coor[4:],curr_coor[3]) # curr_coor contains quaternion in the last 4 elements
            curr_pos = curr_coor[:3]
            # curr_pos = [-0.17,0.35,0.55]

            res1 = self.model_1(color_vis)[0]  # seg model
            res2 = self.model_2(color_vis)[0]  # obb model

            boxes = res1.boxes
            masks = res1.masks
            obb   = res2.obb

            has_boxes = (boxes is not None and len(boxes) > 0)
            has_masks = (masks is not None and len(masks) > 0)
            has_obb   = (obb   is not None and len(obb)   > 0)

            total_rings = 0
            intend_seg_mask = np.array([], dtype=object)
            intend_obb_dets = np.empty((0, 5), dtype=np.float32)

            if (not has_boxes and not has_obb):
                print("No detections from both model_1 (seg) and model_2 (obb).")
                self.go_ahead = False
                tube_location = curr_coor
            if has_obb:
                cls2   = obb.cls.cpu().numpy().astype(int).reshape(-1)
                xywhr  = obb.xywhr.cpu().numpy()   # (N, 5): cx cy w h r
                xyxyxyxy = (obb.xyxyxyxy.cpu().numpy())
                xyxyxyxy = xyxyxyxy.reshape(xyxyxyxy.shape[0], -1)  # (N, 8): x1 y1 x2 y2 x3 y3 x4 y4
                # print(xyxyxyxy.shape)
                # print(xywhr.shape)
                obb_data = np.hstack((xyxyxyxy, xywhr)) # (N, 13): x1 y1 x2 y2 x3 y3 x4 y4 cx cy w h r
                target_class_2 = CLASS_FOR_LYING_TUBES["whole_tubes"]
                mask2  = (cls2 == target_class_2)
                intend_obb_dets = obb_data[mask2]
                total_rings += len(intend_obb_dets)
            if has_masks and has_boxes:
                cls1  = boxes.cls.cpu().numpy().astype(int).reshape(-1)
                seg_vertices = np.array(masks.xy, dtype=object)
                target_class_1 = CLASS_FOR_RING["whole_rings"]
                mask1 = (cls1 == target_class_1)
                intend_seg_mask = seg_vertices[mask1]
                total_rings += len(intend_seg_mask)

            print(f"Total tubes detected: {total_rings}")
            
            if total_rings == 0:
                print("Keep orginal pose.")
                self.go_ahead = False
                tube_location = curr_coor
            else:
                location_map = self.caculate_depth(intend_seg_mask, intend_obb_dets, depth_list, color_vis, depth_vis)
                if location_map is not None:
                    coords = [coord for coord, (_, _, _, name, _, _) in location_map.items() if name == label]
                    coords.sort(key=lambda t: t[1], reverse=True)
                    if len(coords) == 0:
                        print(f"No valid keypoint found for the specified label({label}).")
                        self.go_ahead = False
                        return curr_coor, self.go_ahead, pose
                    # chosen_coord = random.choice(coords) if coords else None
                    # if chosen_coord is None:
                    #     print(f"No valid keypoint found for the specified label({label}).")
                    #     self.go_ahead = False
                    #     return curr_coor, self.go_ahead
                    chosen_coord = coords[0]
                    chosen_seq  = location_map[chosen_coord][4]
                    pose = location_map[chosen_coord][0]
                    rot_z = location_map[chosen_coord][5]
                    print(f"CHOSEN TUBE NUMBER: {chosen_seq}")
                    keypoint_3D_coordinates_under_ef_coor_sys = np.array(chosen_coord)
                    self.go_ahead = self.safety_check(keypoint_3D_coordinates_under_ef_coor_sys, label, pose, chosen_seq, location_map)
                    if self.go_ahead == False:
                        pose = "undefined"
                        print("Safety check failed, tube is too close to other tubes.")
                        return curr_coor, self.go_ahead, pose
                    # transformation_matrix = self.quat_to_rotm(np.array([0.7, 0.7, 0, 0]))
                    transformation_matrix = self.quat_to_rotm(curr_quat)
                    # transformation_matrix = np.array([[0,1,0], [1,0,0], [0,0,-1]])
                    print("transformation matrix from base to the current pose:", transformation_matrix)
                    print("keypoint-on-tube coordinates under (color camera coordinate system == end effector coordinate system) respect to color camera:", keypoint_3D_coordinates_under_ef_coor_sys - self.T_ce)
                    print("keypoint-on-tube coordinates under (color camera coordinate system == end effector coordinate system) respect to end effector:", keypoint_3D_coordinates_under_ef_coor_sys)
                    keypoint_3D_coordinates_under_base_coor_sys = (transformation_matrix @ keypoint_3D_coordinates_under_ef_coor_sys.T).T
                    print("keypoint-on-tube coordinates under base coordinate system respect to end effector:", keypoint_3D_coordinates_under_base_coor_sys)
                    print("end effector(current pos) coordinates under base coordinate system respect to base:", curr_pos)
                    curr_pos += keypoint_3D_coordinates_under_base_coor_sys
                    print("keypoint-on-tube coordinates under base coordinate system respect to base:", curr_pos)
                    if pose == "lying":
                        rot_x = np.deg2rad(180)
                        rot_y = np.deg2rad(0)
                        print("rot_x:", rot_x, "rot_y:", rot_y, "rot_z:", rot_z)
                        orientation = list(self.euler_zyx_to_quaternion(rot_x, rot_y, rot_z))
                    elif pose == "stand":
                        orientation = curr_coor[3:]
                    curr_pos[2] = 0.25
                    tube_location = curr_pos.tolist() + orientation
                    if pose == "lying":
                        tube_location[0] += 0.02
                        tube_location[1] += 0.05
                    
                    # detected x, y difference 0.1 m respect to the base. (mannually measured)
                    if pose == "stand":
                        tube_location[0] += 0.02
                        tube_location[1] += 0.05
                    print("Update the detected pose.")
                else:
                    print("No tubes detected.")
                    print("Keep orginal pose.")
                    tube_location = curr_coor
                    self.go_ahead = False
        else:
            print("Color or depth image is not available.")
            print("Keep orginal pose.")
            tube_location = curr_coor  
            self.go_ahead = False  
        return tube_location, self.go_ahead, pose

        




