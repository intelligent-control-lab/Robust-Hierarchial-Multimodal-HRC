#!/usr/bin/env python
import os,sys
import threading

import numpy as np
import rospy
from std_msgs.msg import String,Float64MultiArray,Bool
from geometry_msgs.msg import Pose,PoseStamped, PoseArray
from sensor_msgs.msg import Image, CameraInfo
import message_filters
from vision_module import TubeDetectorNode
import time
import argparse
from pathlib import Path
FILE_DIR = Path(__file__).parent
import pdb

sys.path.append(f'{FILE_DIR}/../traj_intention')
from Dataset import INTENTION_LIST
# from speech import COMMAND_LIST
COMMAND_LIST = ["stop","short","long", "get up", "spin", "rotate"]


RETRACT_POSITION = (0.2,0,0.19,0,-0.7,-0.7,0)
BASE = (-0.17,0.35,0.55,0,-0.7,-0.7,0) # (-0.18,0.28,0.25,0,-0.7,-0.7,0)

kinova_control_pub = rospy.Publisher("/kinova_demo/pose_cmd", PoseStamped, queue_size=1)
kinova_grip_pub = rospy.Publisher("/siemens_demo/gripper_cmd", Float64MultiArray, queue_size=1)
def ComposePoseFromTransQuat(data_frame):
    pose = Pose()
    pose.position.x = data_frame[0]
    pose.position.y = data_frame[1]
    pose.position.z = data_frame[2]
    pose.orientation.w = data_frame[3]
    pose.orientation.x = data_frame[4]
    pose.orientation.y = data_frame[5]
    pose.orientation.z = data_frame[6]
    return pose
            
class Receiver:
    def __init__(self, vision_module: TubeDetectorNode):
        self.vision_module = vision_module
        self.intention_list = []
        self.command = None
        self.GRIP_TIME = 1.2
        self.REVERT_LIST = {"grip":"open","open":"grip"}
        self.executing = False
        self.hand_getting_object = False
        self.pick_type = None
        self.tube_get = None
        self.tube_grip = None
        self.locate_tubes = False
        self.length_of_pass_points = 0
        self.reachable = True
        self.assembling_pose = None
        self.pose_Array = None
        self.build_topic = None
        self.wheel_flag = Bool(data=False)
        self.spin_count = 0
        self.lift_count = 0

    def receive_pose(self,data):
        pos_x = data.pose.position.x
        pos_y = data.pose.position.y
        pos_z = data.pose.position.z
        ort_w = data.pose.orientation.w
        ort_x = data.pose.orientation.x
        ort_y = data.pose.orientation.y
        ort_z = data.pose.orientation.z
        current_pose = (pos_x,pos_y,pos_z,ort_w,ort_x,ort_y,ort_z)
        self.current_pose = current_pose

    def receive_data(self, data):
        print("called")
        split_data = data.data.split('_')[0]
        if (self.pose_Array and self.wheel_flag and self.build_topic) or split_data in COMMAND_LIST[:3]:
            print(data.data)
            if data.data in INTENTION_LIST:
                action, pose_info = self.decide_send_action(data.data, self.pose_Array, self.wheel_flag, self.build_topic)
                self.assembling_pose = pose_info
                if action[0] and not self.executing:
                    print(action)
                    self.intention_list.append(data.data)
                    threading.Thread(target=self.execute_action, args=(action,), daemon=True).start()
                    # self.execute_action(action)
            elif split_data in COMMAND_LIST:
                self.command = split_data
                if self.command == "stop" and self.executing:
                    print("stop！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！")
                    try:
                        self.intention_list.pop(-1)
                    except:
                        pass
                if not self.executing and self.command:
                    old_command = self.command
                    action, pose_info = self.decide_send_action(old_command, self.pose_Array, self.wheel_flag, self.build_topic)
                    self.assembling_pose = pose_info
                    if action[0]:
                        print(action)
                        self.command = None
                        # self.execute_action(action)
                        threading.Thread(target=self.execute_action, args=(action,), daemon=True).start()
            else:
                print("No command received yet!")
        else:
            print("No pose & wheel_flag & building_part received yet!")
            
    def execute_action(self,action,index=0):
        # print(action[0])
        waypoints_list,target_list,unique_actions = self.generate_waypoints(action)
        kinova_control_msg = PoseStamped()
        kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[index])
        kinova_control_pub.publish(kinova_control_msg)
        i = index
        if len(waypoints_list) == 0: return
        self.executing = True
        if i in unique_actions.keys():
            # time.sleep(0.2)
            self.execute_unique_actions(unique_actions[i])
        while i < len(waypoints_list):
            current_pose = self.current_pose
            command = self.command
            # pdb.set_trace()
            if command == "stop" or command == "get up" or command == "spin" or self.reachable == False:
                print("command: ", command)
                DELIVER_INDEX = len(waypoints_list) - 2
                VIEW_INDEX = self.length_of_pass_points + 1
                GET_TUBES = (action[0] == "get_short_tubes" or action[0] == "get_long_tubes")
                if i < DELIVER_INDEX or (GET_TUBES and i < VIEW_INDEX):
                    print(command)
                    self.retract(current_pose,target_list,unique_actions,i)
                    self.reachable = True
                    self.command = None
                    break
            if command in ["long","short"] and f"get_{command}_tubes" not in action:
                print("command: ", command)
                DELIVER_INDEX = len(waypoints_list) - 2
                VIEW_INDEX = self.length_of_pass_points + 1
                GET_TUBES = (action[0] == "get_short_tubes" or action[0] == "get_long_tubes")
                if i < DELIVER_INDEX or (GET_TUBES and i < VIEW_INDEX):
                    print(command)
                    action = self.decide_send_action(command, None, None, None)[0]
                    if action:
                        self.command = None
                        BASE_INDEX = 1
                        self.return_base(current_pose,target_list,unique_actions,i,BASE_INDEX)
                        # self.execute_action(action,BASE_INDEX+1)
                        self.execute_action(action,BASE_INDEX)
                        break

            if self.reached(current_pose,target_list[i]):
                i += 1
                if i in unique_actions.keys():
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
                    time.sleep(1.8)
                    self.execute_unique_actions(unique_actions[i])
                    if (action[0] == "get_short_tubes" or action[0] == "get_long_tubes") and self.locate_tubes:
                        rest_waypoints_list,rest_target_list,rest_unique_actions = self.generate_waypoints_after_view(action)
                        waypoints_list = waypoints_list + rest_waypoints_list
                        target_list = target_list + rest_target_list
                        unique_actions.update(rest_unique_actions)
                        time.sleep(0.5)
                        # print("i: ", i)
                        # print("waypoints list: ", len(waypoints_list), " | target list: ", len(target_list), " | unique_action list: ", len(unique_actions))
                        # print("the i-th element in waypoints_list: ", waypoints_list[i])
                        # print("the i-th element in target_list: ", target_list[i])
                        # print("going to move to detected tube location...")
                        self.locate_tubes = False
                if i < len(waypoints_list):
                    kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[i])
                    kinova_control_pub.publish(kinova_control_msg)
                else: # end
                    print("end")
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
        self.executing = False
        return
    
    def execute_unique_actions(self,unique_actions):
        for i in range(len(unique_actions)):
            print(unique_actions[i])
            if unique_actions[i] == "grip":
                kinova_grip_msg = Float64MultiArray()
                kinova_grip_msg.data = [0] # 0 for close, 1 for open
                kinova_grip_pub.publish(kinova_grip_msg)
                time.sleep(self.GRIP_TIME)
            elif "wait" in unique_actions[i]:
                wait_time = int(unique_actions[i][4:])
                time.sleep(wait_time)
            elif unique_actions[i] == "open":
                kinova_grip_msg = Float64MultiArray()
                kinova_grip_msg.data = [1] # 0 for close, 1 for open
                kinova_grip_pub.publish(kinova_grip_msg) 
                time.sleep(self.GRIP_TIME)
            elif unique_actions[i] == "force_triggered":
                t1 = time.time()
                old_force = self.force
                # pdb.set_trace()
                while (time.time()-t1) < 15:
                    if (abs(self.force[0]-old_force[0])+abs(self.force[1]-old_force[1])+abs(self.force[2]-old_force[2])) > 15:
                    # if self.hand_getting_object:
                        kinova_grip_msg = Float64MultiArray()
                        kinova_grip_msg.data = [1] # 0 for close, 1 for open
                        kinova_grip_pub.publish(kinova_grip_msg) 
                        time.sleep(self.GRIP_TIME)
                        break
                kinova_grip_msg = Float64MultiArray()
                kinova_grip_msg.data = [1] # 0 for close, 1 for open
                kinova_grip_pub.publish(kinova_grip_msg) 
                time.sleep(self.GRIP_TIME)
            elif unique_actions[i] == "look":
                if self.pick_type != None:
                    pick_type = self.pick_type
                location_of_tube, reachable, pose = self.vision_module.locate_tubes(list(self.current_pose), pick_type)
                self.tube_get = tuple(location_of_tube)
                self.reachable = reachable
                if reachable:
                    print("TRUE detected tube location: ", self.tube_get)
                    if pick_type == "short":
                        if pose == "stand":
                            raw_grip = list(self.tube_get)
                            raw_grip[2] = -0.04
                            self.tube_grip = tuple(raw_grip)
                        elif pose == "lying":
                            raw_grip = list(self.tube_get)
                            raw_grip[2] = -0.15
                            self.tube_grip = tuple(raw_grip)
                    else:
                        if pose == "stand":
                            raw_grip = list(self.tube_get)
                            raw_grip[2] = 0.15
                            self.tube_grip = tuple(raw_grip)
                        elif pose == "lying":
                            raw_grip = list(self.tube_get)
                            raw_grip[2] = -0.15
                            self.tube_grip = tuple(raw_grip)
                else:
                    print("Tube not reachable, Going to retract and try again!")
                    self.tube_grip = self.tube_get
                print("LOOKING IS DONE")
                self.locate_tubes = True
            else:
                print(f"Invalid unique actions[{i}]!")

    def hand_get(self,data):
        force = data.data
        self.force = force
        # FORCE_DEFAULT = (6.6,-3,-13)
        # if (abs(force[0]-FORCE_DEFAULT[0])+abs(force[1]-FORCE_DEFAULT[1])+abs(force[2]-FORCE_DEFAULT[2])) > 3:
        #     self.hand_getting_object = True

    def retract(self,current_pose,ori_targets,ori_unique_actions,index):
        print("retract")
        kinova_control_msg = PoseStamped()
        kinova_control_msg.pose = ComposePoseFromTransQuat(current_pose)
        kinova_control_pub.publish(kinova_control_msg)
        # revert actions
        target_list = ori_targets[:index][::-1]
        waypoints_list = []
        for i in range(len(target_list)):
            if i == 0:
                tmp = []
                for j in range(len(target_list[i])):
                    tmp.append(target_list[i][j]+0.7*(target_list[i][j]-current_pose[j]))
                waypoints_list.append(tmp)
            if i > 0:
                tmp = []
                for j in range(len(target_list[i])):
                    tmp.append(target_list[i][j]+0.7*(target_list[i][j]-target_list[i-1][j]))
                waypoints_list.append(tmp)
        
        # revert unique actions
        unique_actions = {}
        for unique_index in ori_unique_actions.keys():
            if unique_index <= index:
                unique_actions[index-unique_index] = []
                for unique_action in ori_unique_actions[unique_index]:
                    if "wait" not in unique_action and "force_triggered" not in unique_action and "look" not in unique_action:
                        # pdb.set_trace()
                        unique_actions[index-unique_index].append(self.REVERT_LIST[unique_action])

        # pdb.set_trace()
        i = 0
        kinova_control_msg = PoseStamped()
        kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[0])
        kinova_control_pub.publish(kinova_control_msg)
        # pdb.set_trace()
        if i in unique_actions.keys():
            kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[0])
            kinova_control_pub.publish(kinova_control_msg)
            time.sleep(0.5)
            self.execute_unique_actions(unique_actions[i])
        while i < len(waypoints_list):
            current_pose = self.current_pose
            if self.reached(current_pose,target_list[i]):
                i += 1
                if i in unique_actions.keys():
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
                    time.sleep(1.8)
                    self.execute_unique_actions(unique_actions[i])
                if i < len(waypoints_list):
                    kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[i])
                    kinova_control_pub.publish(kinova_control_msg)
                else:
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
        return
    
    def return_base(self,current_pose,ori_targets,ori_unique_actions,index,base_index):
        print("return base")
        kinova_control_msg = PoseStamped()
        kinova_control_msg.pose = ComposePoseFromTransQuat(current_pose)
        kinova_control_pub.publish(kinova_control_msg)
        # revert actions
        if index <= base_index: # make sure that the robot indeed get to base position
            target_list = ori_targets[index:base_index+1]
        else:
            target_list = ori_targets[base_index:index][::-1]
        waypoints_list = []
        for i in range(len(target_list)):
            if i == 0:
                tmp = []
                for j in range(len(target_list[i])):
                    tmp.append(target_list[i][j]+0.5*(target_list[i][j]-current_pose[j]))
                waypoints_list.append(tmp)
            if i > 0:
                tmp = []
                for j in range(len(target_list[i])):
                    tmp.append(target_list[i][j]+0.5*(target_list[i][j]-target_list[i-1][j]))
                waypoints_list.append(tmp)
        
        # revert unique actions
        unique_actions = {}
        for unique_index in ori_unique_actions.keys():
            if unique_index <= index:
                unique_actions[index-unique_index] = []
                for unique_action in ori_unique_actions[unique_index]:
                    if "wait" not in unique_action and "force_triggered" not in unique_action and "look" not in unique_action:
                        # pdb.set_trace()
                        unique_actions[index-unique_index].append(self.REVERT_LIST[unique_action])

        # pdb.set_trace()
        i = 0
        kinova_control_msg = PoseStamped()
        kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[0])
        kinova_control_pub.publish(kinova_control_msg)
        # pdb.set_trace()
        if i in unique_actions.keys():
            kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[0])
            kinova_control_pub.publish(kinova_control_msg)
            time.sleep(0.5)
            self.execute_unique_actions(unique_actions[i])
        while i < len(waypoints_list):
            current_pose = self.current_pose
            if self.reached(current_pose,target_list[i]):
                i += 1
                if i in unique_actions.keys():
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
                    time.sleep(1.8)
                    self.execute_unique_actions(unique_actions[i])
                if i < len(waypoints_list):
                    kinova_control_msg.pose = ComposePoseFromTransQuat(waypoints_list[i])
                    kinova_control_pub.publish(kinova_control_msg)
                else:
                    kinova_control_msg.pose = ComposePoseFromTransQuat(target_list[i-1])
                    kinova_control_pub.publish(kinova_control_msg)
        return

    def generate_waypoints_after_view(self,action):
        waypoints_list = []
        if action[0] == "get_short_tubes":
            ready = (0.1,0.22,0.25,0,-0.7,-0.7,0)
            base = BASE
            deliver = (0.4,0.25,0.25,0,-0.7,-0.6,-0.2) # TODO: move with hand
            short_tube_top = self.tube_get
            raw_grip = list(self.tube_grip)
            raw_grip[2] = 0.50
            tube_grip_up = tuple(raw_grip)
            pass_points = self.computer_pass_points(base, short_tube_top, 0.05)
            pass_points_grip = self.computer_pass_points(short_tube_top, self.tube_grip, 0.4)
            pass_points_grip_up = self.computer_pass_points(self.tube_grip, tube_grip_up, 0.4)
            pass_points_back_to_ready = self.computer_pass_points(tube_grip_up, ready, 0.3)
            target_list = pass_points + pass_points_grip + pass_points_grip_up + pass_points_back_to_ready + [ready,deliver,ready]
            unique_actions = {target_list.index(self.tube_grip)+1+self.length_of_pass_points:["grip"],target_list.index(deliver)+1+self.length_of_pass_points:["force_triggered"]}
            speed = [0.7] * len(target_list)
            speed[-1] = 0

        if action[0] == "get_long_tubes":
            ready = (0.1,0.22,0.35,0,-0.7,-0.7,0)
            base = BASE
            deliver = (0.4,0.25,0.35,0,-0.7,-0.6,-0.2) # TODO: move with hand
            long_tube_top = self.tube_get
            raw_grip = list(self.tube_grip)
            raw_grip[2] = 0.50
            tube_grip_up = tuple(raw_grip)
            pass_points = self.computer_pass_points(base, long_tube_top, 0.05)
            pass_points_grip = self.computer_pass_points(long_tube_top, self.tube_grip, 0.4)
            pass_points_grip_up = self.computer_pass_points(self.tube_grip, tube_grip_up, 0.4)
            pass_points_back_to_ready = self.computer_pass_points(tube_grip_up, ready, 0.2)
            target_list = pass_points + pass_points_grip + pass_points_grip_up + pass_points_back_to_ready + [ready,deliver,ready]
            unique_actions = {target_list.index(self.tube_grip)+1+self.length_of_pass_points:["grip"],target_list.index(deliver)+1+self.length_of_pass_points:["force_triggered"]}
            speed = [0.7] * len(target_list)
            speed[-1] = 0
        for i in range(len(target_list)):
            if i == 0:
                waypoints_list.append(target_list[i])
            else:
                tmp = []
                for j in range(len(target_list[i])):
                    if j < 3: # only adjust position points
                        tmp.append(target_list[i][j]+speed[i]*(target_list[i][j]-target_list[i-1][j]))
                    else: # keep augular points stay as target points
                        tmp.append(target_list[i][j])
                waypoints_list.append(tmp)
        return waypoints_list[1:],target_list[1:],unique_actions

    def convert_quaternion_to_euler(self, quat):
        w, x, y, z = quat
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
        pitch = np.arcsin(2 * (w * y - z * x))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
        return roll, pitch, yaw
        
    def convert_euler_to_quaternion(self, roll, pitch, yaw):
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

    def angle_lerp_shortest(self, z1, z2, t):
        """z1,z2: 弧度; t ∈ [0,1]。按最短路径插值 yaw(z)。"""
        d = np.arctan2(np.sin(z2 - z1), np.cos(z2 - z1))
        return z1 + t * d

    def computer_pass_points(self, pos1: tuple, pos2: tuple, step_size: float):
        ease_power = 6
        p0 = np.array(pos1[:3], dtype=float)
        p1 = np.array(pos2[:3], dtype=float)
        ori_0 = np.array(pos1[3:], dtype=float)
        ori_1 = np.array(pos2[3:], dtype=float)
        x1, y1, z1 = self.convert_quaternion_to_euler(ori_0)
        x2, y2, z2 = self.convert_quaternion_to_euler(ori_1)
        delta = p1 - p0
        dist = np.linalg.norm(delta)
        if dist < 1e-6:
            return [pos1]
        n_steps = max(int(np.ceil(dist / step_size)), 1)
        pass_points = []
        s = np.linspace(0.0, 1.0, n_steps + 1)
        t_all = 1.0 - (1.0 - s)**ease_power
        for t in t_all:
            pt = (1 - t) * p0 + t * p1
            if t == 0:
                ori_t = ori_0
            else:
                z_t = self.angle_lerp_shortest(z1, z2, t)
                ori_t = self.convert_euler_to_quaternion(x1, y1, z_t)
            pass_points.append(tuple(np.append(pt, ori_t).tolist()))
        return pass_points[:-1]


    def generate_waypoints(self,action):
        waypoints_list = []
        if action[0] == "get_short_tubes":
            retract = RETRACT_POSITION
            ready = (0.1,0.22,0.25,0,-0.7,-0.7,0)
            base = BASE
            self.pick_type = "short"
            pass_points = self.computer_pass_points(ready, base, 0.4)
            self.length_of_pass_points = len(pass_points)
            target_list = pass_points + [base]
            unique_actions = {target_list.index(base)+1:["look"]}
            speed = [0.7] * len(target_list)
        elif action[0] == "get_long_tubes":
            retract = RETRACT_POSITION
            ready = (0.1,0.22,0.35,0,-0.7,-0.7,0)
            base = BASE
            self.pick_type = "long"
            pass_points = self.computer_pass_points(ready, base, 0.4)
            self.length_of_pass_points = len(pass_points)
            target_list = pass_points + [base]
            unique_actions = {target_list.index(base)+1:["look"]}
            speed = [0.7] * len(target_list)

        if action[0] == "spin_bottom": 
            ready = (0.1,0.22,0.1,0,-0.7,-0.7,0) 
            grip = self.assembling_pose
            grip = (grip[0],grip[1],-0.12,grip[3],grip[4],grip[5],grip[6])
            assembling_pose_top = (grip[0],grip[1],0.1,grip[3],grip[4],grip[5],grip[6])
            
            first_ninety_degree_spin = (grip[0],grip[1],grip[2],0,0.7,0.7,0)
            second_ninety_degree_spin = (grip[0],grip[1],grip[2],0,0,1,0)
            third_ninety_degree_spin = (grip[0],grip[1],grip[2],0,-0.7,0.7,0)
            forth_ninety_degree_spin = (grip[0],grip[1],grip[2],0,1,0,0)
            move_up_4 = (grip[0],grip[1],0.19,0,1,0,0)
            
            if self.spin_count == 1:
                pass_points = self.computer_pass_points(ready, assembling_pose_top, 0.05)
                tube_grip_pass_point = self.computer_pass_points(assembling_pose_top, grip, 0.2)
                grip_to_first_ninety_degree_pass_point = self.computer_pass_points(grip, first_ninety_degree_spin, 0.05)
                target_list = pass_points + tube_grip_pass_point + grip_to_first_ninety_degree_pass_point + [first_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(first_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 2:
                grip = first_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, second_ninety_degree_spin, 0.05)
                target_list = grip_to_second_ninety_degree_pass_point + [second_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(second_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 3:
                grip = second_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, third_ninety_degree_spin, 0.05)
                target_list = grip_to_second_ninety_degree_pass_point + [third_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(third_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 4:
                grip = third_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, forth_ninety_degree_spin, 0.05)
                move_up_pass_point = self.computer_pass_points(forth_ninety_degree_spin, move_up_4, 0.05)
                back_to_ready_pass_point = self.computer_pass_points(move_up_4, ready, 0.2)
                target_list = grip_to_second_ninety_degree_pass_point + move_up_pass_point + back_to_ready_pass_point + [ready]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(forth_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
        elif action[0] == "spin_top":
            ready = (0.1,0.22,0.25,0,-0.7,-0.7,0) 
            grip = self.assembling_pose
            assembling_pose_top = (grip[0],grip[1],0.25,grip[3],grip[4],grip[5],grip[6])
            
            first_ninety_degree_spin = (grip[0],grip[1],grip[2],0,0.7,0.7,0)
            second_ninety_degree_spin = (grip[0],grip[1],grip[2],0,0,1,0)
            third_ninety_degree_spin = (grip[0],grip[1],grip[2],0,-0.7,0.7,0)
            forth_ninety_degree_spin = (grip[0],grip[1],grip[2],0,1,0,0)
            move_up_4 = (grip[0],grip[1],0.29,0,1,0,0)
            
            if self.spin_count == 1:
                pass_points = self.computer_pass_points(ready, assembling_pose_top, 0.05)
                tube_grip_pass_point = self.computer_pass_points(assembling_pose_top, grip, 0.2)
                grip_to_first_ninety_degree_pass_point = self.computer_pass_points(grip, first_ninety_degree_spin, 0.05)
                target_list = pass_points + tube_grip_pass_point + grip_to_first_ninety_degree_pass_point + [first_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(first_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 2:
                grip = first_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, second_ninety_degree_spin, 0.05)
                target_list = grip_to_second_ninety_degree_pass_point + [second_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(second_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 3:
                grip = second_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, third_ninety_degree_spin, 0.05)
                target_list = grip_to_second_ninety_degree_pass_point + [third_ninety_degree_spin]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(third_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.spin_count == 4:
                grip = third_ninety_degree_spin
                grip_to_second_ninety_degree_pass_point = self.computer_pass_points(grip, forth_ninety_degree_spin, 0.05)
                move_up_pass_point = self.computer_pass_points(forth_ninety_degree_spin, move_up_4, 0.05)
                back_to_ready_pass_point = self.computer_pass_points(move_up_4, ready, 0.2)
                target_list = grip_to_second_ninety_degree_pass_point + move_up_pass_point + back_to_ready_pass_point + [ready]
                unique_actions = {target_list.index(grip)+1:["grip"], target_list.index(forth_ninety_degree_spin)+1:["open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0

        if action[0] == "lift_up_bottom":
            ready = (0.1,0.22,0.25,0,-0.7,-0.7,0) 
            grip = self.assembling_pose
            grip = (grip[0],grip[1],-0.12,grip[3],grip[4],grip[5],grip[6])
            assembling_pose_top = (grip[0],grip[1],0.25,grip[3],grip[4],grip[5],grip[6])
            assembling_height = (grip[0],grip[1],0.01,grip[3],grip[4],grip[5],grip[6])
            
            if self.lift_count == 1:
                pass_points = self.computer_pass_points(ready, assembling_pose_top, 0.1)
                tube_grip_pass_point = self.computer_pass_points(assembling_pose_top, grip, 0.05)
                tube_up_pass_point = self.computer_pass_points(grip, assembling_height, 0.05)
                
                target_list = pass_points + tube_grip_pass_point + tube_up_pass_point + [assembling_height] 
                unique_actions = {target_list.index(grip)+1:["grip"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.lift_count == 2:  
                back_to_top_pass_point = self.computer_pass_points(assembling_height, assembling_pose_top, 0.1)
                back_to_ready_pass_point = self.computer_pass_points(assembling_pose_top, ready, 0.05)
            
                target_list = back_to_top_pass_point + back_to_ready_pass_point + [ready] 
                unique_actions = {target_list.index(assembling_height)+1:["wait5","open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
        elif action[0] == "lift_up_top":
            ready = (0.1,0.22,0.25,0,-0.7,-0.7,0) 
            grip = self.assembling_pose
            grip = (grip[0],grip[1],0.12,grip[3],grip[4],grip[5],grip[6])
            assembling_pose_top_come = (grip[0],grip[1],0.31,grip[3],grip[4],grip[5],grip[6])
            assembling_pose_top_back = (grip[0],grip[1],0.37,grip[3],grip[4],grip[5],grip[6])
            assembling_height = (grip[0],grip[1],0.22,grip[3],grip[4],grip[5],grip[6])
            if self.lift_count == 1:
                pass_points = self.computer_pass_points(ready, assembling_pose_top_come, 0.1)
                tube_grip_pass_point = self.computer_pass_points(assembling_pose_top_come, grip, 0.05)
                tube_up_pass_point = self.computer_pass_points(grip, assembling_height, 0.05)
                
                target_list = pass_points + tube_grip_pass_point + tube_up_pass_point + [assembling_height] 
                unique_actions = {target_list.index(grip)+1:["grip"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0
            elif self.lift_count == 2:
                back_to_top_pass_point = self.computer_pass_points(assembling_height, assembling_pose_top_back, 0.2)
                back_to_ready_pass_point = self.computer_pass_points(assembling_pose_top_back, ready, 0.05)
            
                target_list = back_to_top_pass_point + back_to_ready_pass_point + [ready] 
                unique_actions = {target_list.index(assembling_height)+1:["wait5","open"]}  
                speed = [0.4] * len(target_list)
                speed[-1] = 0

        waypoints_list = []
        for i in range(len(target_list)):
            if i == 0:
                waypoints_list.append(target_list[i])
            else:
                tmp = []
                for j in range(len(target_list[i])):
                    if j < 3: # only adjust position points
                        tmp.append(target_list[i][j]+speed[i]*(target_list[i][j]-target_list[i-1][j]))
                    else: # keep augular points stay as target points
                        tmp.append(target_list[i][j])
                waypoints_list.append(tmp)
        return waypoints_list,target_list,unique_actions

    def extract_pose_params(self, poses: list, wheel_flag: bool):
        # 过滤掉 y > 0.4 的 pose
        poses = [p for p in poses if p[1] <= 0.4 and p[0] < 0.8]

        n = len(poses)
        print(f"extract_pose_params: {n} poses after filtering")
        if n == 0:
            raise ValueError("no vaild pose")
        if any(len(p) < 7 for p in poses):
            raise ValueError("each pose should contains at least 7 elements")

        # n==1 or n==2
        if n in (1, 2):
            order = sorted(range(n), key=lambda i: poses[i][0])  # 按 x 升序

            if n == 1:
                idx_xy = idx_q = order[0]
                x = poses[idx_xy][0] - 0.03
            else:  # n == 2
                if wheel_flag.data:
                    # 默认: 取最小的做 x,y；大的做 qx,qy
                    idx_xy, idx_q = order[0], order[0]
                    x = poses[idx_xy][0] - 0.05
                else:
                    # wheel_flag=True: 取较大的做 x,y；较大的做 qx,qy
                    idx_xy, idx_q = order[1], order[0]
                    x = poses[idx_xy][0] - 0.04

            y = poses[idx_xy][1] - 0.03
            qx, qy = poses[idx_q][3], poses[idx_q][4]
            return {
                "x": x, "y": y, "qx": qx, "qy": qy,
                "wheel_flag": wheel_flag.data, "stage": "bottom"
            }

        # n==3 或 n==4
        if n in (3, 4):
            # 最大 x
            order = sorted(range(n), key=lambda i: poses[i][0])  # 升序

            if n == 3:
                small = sorted([i for i in range(n) if poses[i][0] > 0.55],#远
                            key=lambda i: poses[i][0])  # x < -0.1 的两个索引（若满足）
                large = sorted([i for i in range(n) if poses[i][0] < 0.55],
                            key=lambda i: poses[i][0])  # x > -0.1 的两个索引（若满足）
                if len(small) == 2:
                    idx_xy_x  = small[0]                                  # 两个较小x里的更小者
                    idx_other = [i for i in range(n) if i not in small][0]
                    idx_q     = small[1]                                  # 另一点给姿态
                    x  = poses[idx_xy_x][0] - 0.02
                    y  = poses[idx_other][1] - 0.03
                    qx = poses[idx_q][3]; qy = poses[idx_q][4]
                    return {
                        "x": x, "y": y, "qx": qx, "qy": qy,
                        "wheel_flag": wheel_flag.data, "stage": "top"
                    }

                if len(large) == 2:
                    idx_xy_x  = large[0]                                  # 两个 x>-0.1 中较小的 x
                    idx_other = [i for i in range(n) if i not in large][0]
                    idx_q     = large[1]                                  # 另一点给姿态
                    x  = poses[idx_xy_x][0] - 0.02
                    y  = poses[idx_other][1] - 0.03
                    qx = poses[idx_q][3]; qy = poses[idx_q][4]
                    return {
                        "x": x, "y": y, "qx": qx, "qy": qy,
                        "wheel_flag": wheel_flag.data, "stage": "top"
                    }
                
            if n == 4 and self.wheel_flag.data:
                idx_xy, idx_q = order[0], order[1]  # 最小 / 第二小
                x = poses[idx_xy][0] - 0.02
                y = poses[idx_xy][1] + 0.18
            else:
                idx_xy, idx_q = order[-1], order[-2]  # 最大 / 第二大
                x = poses[idx_xy][0] - 0.05
                y = poses[idx_xy][1] - 0.02
            qx, qy = poses[idx_q][3], poses[idx_q][4]
            return {
                "x": x, "y": y, "qx": qx, "qy": qy,
                "wheel_flag": wheel_flag.data, "stage": "top"
            }

        raise ValueError("only support 1~4 poses")

    def decide_send_action(self, data, pose_Array: PoseArray, wheel_flag: bool, build_topic: String):
        # TODO
        if data == "get_connectors": # decide to get short tubes or get long tubes
            return [f"get_{build_topic.data}_tubes"], None
        elif data == "get_screws":
            self.spin_count = self.spin_count % 4
            self.spin_count += 1
            poses = [[p.position.x, p.position.y, p.position.z,p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose_Array.poses]
            stage_info = self.extract_pose_params(poses, wheel_flag)
            if stage_info["stage"] == "top":
                assembling_pos = (stage_info["x"], stage_info["y"], 0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            else:
                assembling_pos = (stage_info["x"], stage_info["y"], -0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            return [f'spin_{stage_info["stage"]}'], assembling_pos
        elif data == "get_wheels":
            self.lift_count = self.lift_count % 2
            self.lift_count += 1
            poses = [[p.position.x, p.position.y, p.position.z,p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose_Array.poses]
            stage_info = self.extract_pose_params(poses, wheel_flag)
            if stage_info["stage"] == "top":
                assembling_pos = (stage_info["x"], stage_info["y"], 0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            else:
                assembling_pos = (stage_info["x"], stage_info["y"], -0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            return [f'lift_up_{stage_info["stage"]}'], assembling_pos
        elif data == "get up":
            self.lift_count = self.lift_count % 2
            self.lift_count += 1
            poses = [[p.position.x, p.position.y, p.position.z,p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose_Array.poses]
            stage_info = self.extract_pose_params(poses, wheel_flag)
            if stage_info["stage"] == "top":
                assembling_pos = (stage_info["x"], stage_info["y"], 0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            else:
                assembling_pos = (stage_info["x"], stage_info["y"], -0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            return [f'lift_up_{stage_info["stage"]}'], assembling_pos
        elif data == "spin" or data == "rotate":
            self.spin_count = self.spin_count % 4
            self.spin_count += 1
            poses = [[p.position.x, p.position.y, p.position.z,p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose_Array.poses]
            stage_info = self.extract_pose_params(poses, wheel_flag)
            if stage_info["stage"] == "top":
                assembling_pos = (stage_info["x"], stage_info["y"], 0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            else:
                assembling_pos = (stage_info["x"], stage_info["y"], -0.1, 0, stage_info["qx"], stage_info["qy"], 0)
            return [f'spin_{stage_info["stage"]}'], assembling_pos
        elif data == "stop":
            return None, None
        elif data == "short" or data == "long":
            return [f"get_{data}_tubes"], None
        elif build_topic.data == "short" or build_topic.data == "long":
            return [f"get_{build_topic.data}_tubes"], None
        else:
            return None, None

    def reached(self,current_pose,target_pose):
        pos_gap = abs(current_pose[0]-target_pose[0])+abs(current_pose[1]-target_pose[1])+abs(current_pose[2]-target_pose[2])
        if pos_gap > 0.07:
            # print(f"pos_gap:{pos_gap}")
            return False
        else:
            w,x,y,z = target_pose[3],target_pose[4],target_pose[5],target_pose[6]
            sqrt_sum = (w**2+x**2+y**2+z**2)**0.5
            w,x,y,z = w/sqrt_sum,x/sqrt_sum,y/sqrt_sum,z/sqrt_sum
            quat_gap = 1 - (w*current_pose[3]+x*current_pose[4]+y*current_pose[5]+z*current_pose[6])**2
            if quat_gap < 0.05:
                # print(f"quat_gap:{quat_gap}")
                return True
            else:
                # print(f"quat_gap:{quat_gap}")
                return False
            
    def receive_poseArray(self, msg):
        self.pose_Array = msg
    
    def receive_flag(self, msg):
        self.wheel_flag = msg

    def receive_build(self, msg):
        self.build_topic = msg
    
def listener():

    # In ROS, nodes are uniquely named. If two nodes with the same
    # name are launched, the previous one is kicked off. The
    # anonymous=True flag means that rospy will choose a unique
    # name for our 'listener' node so that multiple listeners can
    # run simultaneously.
    vision_module = TubeDetectorNode()
    receiver = Receiver(vision_module)
    rospy.init_node('listener', anonymous=True)
    info_sub_dropped = False

    rospy.Subscriber("/chatter", String, receiver.receive_data)
    rospy.Subscriber("/pose", PoseArray, receiver.receive_poseArray)
    rospy.Subscriber("/wheel_flag", Bool, receiver.receive_flag)
    rospy.Subscriber("/build", String, receiver.receive_build)
    rospy.Subscriber("/kinova/pose_tool_in_base", PoseStamped, receiver.receive_pose, queue_size=1)
    rospy.Subscriber("/kinova/tool_force",Float64MultiArray,receiver.hand_get)
    color_info_sub = rospy.Subscriber("/camera/color/camera_info",CameraInfo,vision_module.process_color_info_msg)
    depth_info_sub = rospy.Subscriber("/camera/depth/camera_info",CameraInfo,vision_module.process_depth_info_msg)
    color_sub = message_filters.Subscriber("/camera/color/image_rect_color", Image)
    depth_sub = message_filters.Subscriber("/camera/depth_registered/sw_registered/image_rect_raw", Image)
    ts = message_filters.ApproximateTimeSynchronizer([color_sub, depth_sub],queue_size=10,slop=0.1)
    ts.registerCallback(vision_module.process_msg)
    rate = rospy.Rate(30)
    while not rospy.is_shutdown():
        if not info_sub_dropped and vision_module.is_initialized():
            print("Time to drop the info_msg subscribers")
            color_info_sub.unregister()
            depth_info_sub.unregister()
            info_sub_dropped = True
        rate.sleep()

if __name__ == '__main__':
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--stageI_done', action="store_true",
    #                 help="whether to set stage I as done")
    # parser.add_argument('--user_spin', action="store_true",
    #                 help="user study on spin")
    # args = parser.parse_args()
    listener()
    # print("ok")