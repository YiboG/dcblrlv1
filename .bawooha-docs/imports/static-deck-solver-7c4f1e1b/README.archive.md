# 舰载机甲板回收-保障-放飞静态调度（static_deck_v1）

六档已验收：1/4/6/12/13 机固定阵位 + 15 机前挤自由停放（parking_mode=packed_forward）。

## 依赖
    pip install shapely ortools numpy

## 快速开始
    python run_static.py examples/13ac_input.json --sizes 12 13 --budget 600
    python run_static.py examples/13ac_input.json --sizes 15 --packed --budget 900

## 算法（a+b 混合流程）
回收停放（自保障优先+出口剪枝+DFS回溯）→ 事件驱动保障链（认领/让位复用，统一回溯搜索）
→ 按阵位出发等级（baseData.cursite.departureLevel，0 最高，同级弓侧优先）串行放飞。
输出计划含全部轨迹/时刻，经连续间距、发动机状态、机后净空、F1/F2/F4/F6 独立审计。

## 输入格式
baseData+batches 的系统院 JSON（见 examples/13ac_input.json）；static_schedule_v1 字段定义
L 禁区、跨机互斥与 parking_mode。飞机到达按 recoveryOrder 等差 2 分钟重排。

## 边界
C_max 为可行解非最优；前挤模式机队 >13 需 --packed 自动克隆合成；详见随附报告。
