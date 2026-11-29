import rospy
from std_msgs.msg import String,Bool
from geometry_msgs.msg import PoseArray
# import message_filters

class TestPose:
    def __init__(self):
        self.pose = None
        self.build_topic = None
        self.wheel_flag = None

    def extract_pose_params(self, pose, wheel_flag, build_topic):
        poses = [[p.position.x, p.position.y, p.position.z,p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose.poses]
        # 过滤掉 y > 0.4 的 pose
        poses = [p for p in poses if p[1] <= 0.4]
        # print("p with y <= 0.4: ", [p for p in poses if p[1] <= 0.4])
        n = len(poses)
        print(n)
        if n == 0:
            raise ValueError("no vaild pose")
        if any(len(p) < 7 for p in poses):
            raise ValueError("each pose should contains at least 7 elements")

        # n==1 or n==2
        if n in (1, 2):
            order = sorted(range(n), key=lambda i: poses[i][0])  # 按 x 升序

            if n == 1:
                idx_xy = idx_q = order[0]
            else:  # n == 2
                if wheel_flag.data:
                    # 默认: 取最小的做 x,y；大的做 qx,qy
                    idx_xy, idx_q = order[0], order[0]
                else:
                    # wheel_flag=True: 取较大的做 x,y；较大的做 qx,qy
                    idx_xy, idx_q = order[0], order[0]

            x = poses[idx_xy][0] - 0.01
            y = poses[idx_xy][1]
            qx, qy = poses[idx_q][3], poses[idx_q][4]
            print(f"extract_pose_params: x={x}, y={y}, qx={qx}, qy={qy}, wheel_flag={wheel_flag.data}, stage=bottom", "build_topic=", build_topic.data)

        # n==3 或 n==4
        if n in (3, 4):
            # 最大 x
            order = sorted(range(n), key=lambda i: poses[i][0])  # 升序

            if n == 3:
                small = sorted([i for i in range(n) if poses[i][0] > 0.55],#远
                            key=lambda i: poses[i][0])  # x < -0.1 的两个索引（若满足）
                large = sorted([i for i in range(n) if poses[i][0] < 0.55],
                            key=lambda i: poses[i][0])  # x > -0.1 的两个索引（若满足）
                print(small,"=====", large)
                if len(small) == 2:
                    idx_xy_x  = small[0]                                  # 两个较小x里的更小者
                    idx_other = [i for i in range(n) if i not in small][0]
                    idx_q     = small[1]                                  # 另一点给姿态
                    x  = poses[idx_xy_x][0]
                    y  = poses[idx_other][1]
                    qx = poses[idx_q][3]; qy = poses[idx_q][4]
                    print(f"[n=3 two x<-0.1] x={x}, y={y}, qx={qx}, qy={qy}", "build_topic=", self.build_topic.data)
                    return

                if len(large) == 2:
                    idx_xy_x  = large[0]                                  # 两个 x>-0.1 中较小的 x
                    idx_other = [i for i in range(n) if i not in large][0]
                    idx_q     = large[1]                                  # 另一点给姿态
                    x  = poses[idx_xy_x][0]
                    y  = poses[idx_other][1]
                    qx = poses[idx_q][3]; qy = poses[idx_q][4]
                    print(f"[n=3 two x>-0.1] x={x}, y={y}, qx={qx}, qy={qy}", "build_topic=", self.build_topic.data)
                    return
                
            if n == 4 and self.wheel_flag.data:
                idx_xy, idx_q = order[0], order[1]  # 最小 / 第二小
                x = poses[idx_xy][0]
                y = poses[idx_xy][1] + 0.2
            else:
                idx_xy, idx_q = order[-1], order[-2]  # 最大 / 第二大
                x = poses[idx_xy][0] - 0.02
                y = poses[idx_xy][1]
            qx, qy = poses[idx_q][3], poses[idx_q][4]
            print(f"extract_pose_params: x={x}, y={y}, qx={qx}, qy={qy}, wheel_flag={self.wheel_flag.data}, stage=top", "build_topic=", self.build_topic.data)
            return
        
        raise ValueError("只支持 1~4 个 pose")
    
    def dbg_pose(self, msg):
        self.pose = msg
    
    def dbg_flag(self, msg):
        self.wheel_flag = msg

    def dbg_build(self, msg):
        self.build_topic = msg
    
    def tick(self, _):
        if self.pose and self.wheel_flag and self.build_topic:
            self.extract_pose_params(self.pose, self.wheel_flag, self.build_topic)

if __name__ == '__main__':
    test_pose = TestPose()
    rospy.init_node("test_pose")
    rospy.loginfo("test_pose node started")

    # poses_sub = message_filters.Subscriber("/pose", PoseArray)
    # wheel_flag_sub = message_filters.Subscriber("/wheel_flag", Bool)
    # build_topic_sub = message_filters.Subscriber("/build", String)

    # ats = message_filters.ApproximateTimeSynchronizer(
    #     [poses_sub, wheel_flag_sub, build_topic_sub],
    #     queue_size=20, slop=0.2, allow_headerless=True
    # )
    # ats.registerCallback(extract_pose_params)

    rospy.Subscriber("/pose", PoseArray, test_pose.dbg_pose)
    rospy.Subscriber("/wheel_flag", Bool, test_pose.dbg_flag)
    rospy.Subscriber("/build", String, test_pose.dbg_build)
    rospy.Timer(rospy.Duration(1.0/30.0), test_pose.tick) 
    rospy.spin()