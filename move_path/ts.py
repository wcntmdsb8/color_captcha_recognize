import json

def calc_time_interval(track_list):
    """
    计算trackList中相邻事件的t时间间隔
    :param track_list: trackList数组，每个元素包含 t 字段
    :return: 
        t_list: 排序后的时间戳列表
        intervals: 相邻两个的时间差(ms)
        stats: 简单统计信息
    """
    # 提取所有t，按时间排序（防止原始数据乱序）
    t_list = sorted(item["t"] for item in track_list)
    intervals = []
    for prev_t, curr_t in zip(t_list, t_list[1:]):
        delta = curr_t - prev_t
        intervals.append(delta)

    stats = {}
    if intervals:
        stats["count_events"] = len(t_list)
        stats["count_interval"] = len(intervals)
        stats["min"] = min(intervals)
        stats["max"] = max(intervals)
        stats["avg"] = sum(intervals) / len(intervals)
    return t_list, intervals, stats


if __name__ == "__main__":
    with open(r"move_path\https_json.json","r",encoding="utf-8") as f:
        data = json.load(f)
    trackList = data["gendata"]["trackList"]

    t_list, intervals, stats = calc_time_interval(trackList)
    # 后续打印同上


    t_list, intervals, stats = calc_time_interval(trackList)

    print("=== 时间戳列表 t ===")
    print(t_list)
    print("\n=== 相邻时间间隔(ms) ===")
    print(intervals)
    print("\n=== 统计 ===")
    for k, v in stats.items():
        print(f"{k}: {v}")

    # 打印每一对：(前一个t,后一个t,间隔)
    print("\n=== 明细：(t_prev, t_curr, delta_t) ===")
    for i in range(len(intervals)):
        print(f"t_prev={t_list[i]}, t_curr={t_list[i+1]}, delta={intervals[i]} ms")
