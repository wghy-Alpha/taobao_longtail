"""
按交互类别（behavior_type）分别统计并分析 Taobao UserBehavior 数据集。

功能：
- 对四种交互类别分别统计用户、商品、品类的交互信息
- 对每个交互类别做数据清洗：删除交互数少的用户，或随机采样用户/记录，直至该类别记录数接近目标（默认 5,000,000）
- 为每个交互类别单独计算热门/长尾商品，并筛选合格用户，构建总体/长尾/热门的品类向量
- 计算向量间相似度（Cosine 与 KL）并把结果写入独立报告文件

输出：
- per-behavior 报告文件：taobao_analysis_behavior_{behavior}.txt
- 汇总报告：taobao_analysis_by_behavior_summary.txt

注意：需要在工作目录下有 UserBehavior.csv，且安装 pandas/numpy/scipy
"""

import os
import time
import random
from collections import defaultdict

import pandas as pd
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cosine
from scipy.stats import entropy

# 可选进度条
try:
    from tqdm import tqdm
    USE_TQDM = True
except Exception:
    USE_TQDM = False

# 配置
DATA_FILE = 'UserBehavior.csv'
OUT_DIR = '.'
TARGET_RECORDS_PER_BEHAVIOR = 50000000  # 目标数据规模（尽量接近），已修改为 50,000,000（50M）
MIN_USER_INTERACTIONS = 10  # 最小用户交互数（低于此删除）
SAMPLE_EXAMPLES = 10  # 每个行为输出的示例用户数量
MAX_USERS_TO_ANALYZE = 50000  # 对于相似度计算，最多处理的合格用户数量（上限）

# 热门/长尾参数（与原实现保持一致或可调整）
HOT_PERCENT = 0.1
HOT_MIN = 10
TAIL_PERCENT = 0.4
TAIL_MIN = 10
MIN_LONGTAIL = 3

COLUMNS = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']


def first_pass_counts(chunksize=200000):
    """第一遍扫描：统计每个 behavior 的 user_counts, item_counts, total_records, category_mapping（尽量使用向量化以加速）。

    返回 behavior_stats 字典，每个 entry 包含 user_counts (dict user->count), item_counts (dict), total_records (int), category_mapping (item->cat)
    """
    # 高层说明：该函数以 chunked 方式逐块读取 CSV，避免一次性加载整个文件到内存。
    # 对每个块按行为类型分组，再对用户和商品做 value_counts 以高效统计频次。
    # 同时维护 item -> category 的映射（以最后一次出现为准），并累加每个行为的记录数。
    print('First pass: counting users/items per behavior...')
    start = time.time()
    behavior_stats = {}

    reader = pd.read_csv(DATA_FILE, header=None, names=COLUMNS, chunksize=chunksize)
    iterator = reader
    if USE_TQDM:
        # 估算行数不可靠；使用 unknown iterator with tqdm won't show total
        iterator = tqdm(reader, desc='chunks')

    for chunk in iterator:
        # cast behavior_type to str to keep keys consistent
        chunk['behavior_type'] = chunk['behavior_type'].astype(str)
        # 把当前块按行为类型分组，逐个更新对应行为的统计信息
        for behavior, sub in chunk.groupby('behavior_type'):
            if behavior not in behavior_stats:
                behavior_stats[behavior] = {
                    'user_counts': defaultdict(int),
                    'item_counts': defaultdict(int),
                    'category_mapping': {},
                    'total_records': 0
                }

            behavior_data = behavior_stats[behavior]
            # value_counts is fast
            uc = sub['user_id'].value_counts()
            for uid, cnt in uc.items():
                behavior_data['user_counts'][uid] += int(cnt)

            ic = sub['item_id'].value_counts()
            for iid, cnt in ic.items():
                behavior_data['item_counts'][iid] += int(cnt)

            # 更新品类映射（以最后一次映射为准）
            # 使用 drop_duplicates 保持最后一次映射
            tmp = sub[['item_id', 'category_id']].drop_duplicates(subset='item_id', keep='last')    
            behavior_data['category_mapping'].update(tmp.set_index('item_id')['category_id'].to_dict())

            behavior_data['total_records'] += len(sub)

    elapsed = time.time() - start
    print(f'First pass completed in {elapsed:.1f}s. Behaviors found: {list(behavior_stats.keys())}')
    for behavior, behavior_data in behavior_stats.items():
        print(f'  Behavior {behavior}: {behavior_data["total_records"]:,} records, users: {len(behavior_data["user_counts"]):,}, items: {len(behavior_data["item_counts"]):,}')

    return behavior_stats


def sample_users_by_behavior(behavior_stats, target_records=TARGET_RECORDS_PER_BEHAVIOR, min_user_interactions=MIN_USER_INTERACTIONS):
    """基于第一遍统计，按行为随机抽样用户：随机排列用户列表并累加其交互数，直到接近 target_records。

    返回 sampled_users_per_behavior: {behavior: {'users': set(user_ids), 'estimated_records': int}}
    """
    # 说明：此处按用户进行采样（而非按记录逐条抽样），因为我们的目标是采集用户的全部交互记录，
    # 这样二次扫描时可以仅收集这些用户的记录，显著减少 IO/内存开销。
    print('Sampling users per behavior to reach target records...')
    sampled = {}
    for behavior, behavior_data in behavior_stats.items():
        users = list(behavior_data['user_counts'].items())  # list of (user, count)
        # 先筛掉低交互用户
        users = [uc for uc in users if uc[1] >= min_user_interactions]
        if not users:
            # 如果没有足够活跃用户则保留所有用户
            users = list(behavior_data['user_counts'].items())

        # 随机打乱
        random.shuffle(users)

        sel = set()
        cum = 0
        for uid, cnt in users:
            sel.add(uid)
            cum += int(cnt)
            if cum >= target_records:
                break

        if cum == 0:
            # 如果采样结果为空，回退：选取所有用户
            sel = set(behavior_data['user_counts'].keys())
            cum = behavior_data.get('total_records', sum(behavior_data['user_counts'].values()))

        sampled[behavior] = {'users': sel, 'estimated_records': cum}
        print(f'  Behavior {behavior}: sampled users={len(sel):,}, estimated records={cum:,}')

    return sampled


def second_pass_collect(sampled_users_per_behavior, chunksize=200000):
    """第二遍扫描：只收集被采样用户的交互记录，返回每个行为的 user_items, item_counts, category_mapping, total_records"""
    # 说明：第二遍只保留第一遍决定要采样的用户的记录。对于每个行为，我们只维护：
    # - user_items: 每个用户的 item 列表（用于后续构建用户向量）
    # - item_counts: 被采样用户中的 item 出现次数（用于确定 hot/longtail）
    # 此策略避免在内存中保存未被采样用户的数据。
    print('Second pass: collecting interactions for sampled users...')
    start = time.time()

    # 初始化结构
    collected = {}
    for behavior, info in sampled_users_per_behavior.items():
        collected[behavior] = {
            'user_items': defaultdict(list),
            'item_counts': defaultdict(int),
            'category_mapping': {},
            'total_records': 0
        }

    # 为避免在每个 chunk 中反复让 pandas 推断大型集合的 dtype，
    # 预先把每个行为的用户集合转换为字符串类型的 pandas.Index，
    # 这样 .isin() 的目标是一个 Index，会更快也更稳定。
    users_index_map = {}
    for behavior, info in sampled_users_per_behavior.items():
        us = info.get('users') or set()
        # ensure strings
        users_index_map[behavior] = pd.Index([str(u) for u in us])

    reader = pd.read_csv(DATA_FILE, header=None, names=COLUMNS, chunksize=chunksize)
    iterator = reader
    if USE_TQDM:
        iterator = tqdm(reader, desc='collect_chunks')

    for chunk in iterator:
        # normalize columns once per chunk
        chunk['behavior_type'] = chunk['behavior_type'].astype(str)
        # convert user_id to str once to avoid repeated conversions inside the loop
        chunk_user_ids = chunk['user_id'].astype(str)

        for behavior, info in sampled_users_per_behavior.items():
            users_index = users_index_map.get(behavior)
            if users_index is None or len(users_index) == 0:
                continue
            # 过滤当前块中属于此行为且用户在采样集合内的记录
            mask = (chunk['behavior_type'] == behavior) & (chunk_user_ids.isin(users_index))
            sub = chunk.loc[mask, ['user_id', 'item_id', 'category_id']]
            if sub.empty:
                continue

            # groupby user_id to aggregate items per user in this chunk
            for uid, grp in sub.groupby('user_id'):
                items = grp['item_id'].tolist()
                collected[behavior]['user_items'][uid].extend(items)
                for it in items:
                    collected[behavior]['item_counts'][it] += 1

            # update category mapping
            tmp = sub[['item_id', 'category_id']].drop_duplicates(subset='item_id', keep='last')
            collected[behavior]['category_mapping'].update(tmp.set_index('item_id')['category_id'].to_dict())
            collected[behavior]['total_records'] += len(sub)

    elapsed = time.time() - start
    print(f'Second pass completed in {elapsed:.1f}s')
    for behavior, behavior_data in collected.items():
        print(f'  Behavior {behavior}: collected {behavior_data["total_records"]:,} records, users: {len(behavior_data["user_items"]):,}, items: {len(behavior_data["item_counts"]):,}')

    return collected


def analyze_behavior(behavior, behavior_data, out_dir=OUT_DIR):
    """对单个行为完成筛选、向量构建与相似度计算，并写报告。传入的 behavior_data 应当是 second_pass_collect 返回的结构项。"""
    print(f'=== Analyzing behavior {behavior} ===')
    user_items = behavior_data['user_items']
    item_counts = behavior_data['item_counts']
    category_mapping = behavior_data['category_mapping']
    total_records = behavior_data['total_records']

    print(f'  After collecting: {total_records:,} records, users: {len(user_items):,}, items: {len(item_counts):,}')

    # 1. 筛选合格用户（基于收集后的数据）
    user_counts = {u: len(v) for u, v in user_items.items()}
    eligible_users = {uid for uid, cnt in user_counts.items() if cnt >= MIN_USER_INTERACTIONS}

    print(f'  Eligible users (interactions >= {MIN_USER_INTERACTIONS}): {len(eligible_users):,}')
    if not eligible_users:
        print(f'  No eligible users for behavior {behavior}, skipping')
        return None

    # 2. 确定热门和长尾商品
    sorted_items = sorted(item_counts.items(), key=lambda x: x[1], reverse=True)
    n_items = len(sorted_items)
    top_k = max(HOT_MIN, int(n_items * HOT_PERCENT))
    tail_k = max(TAIL_MIN, int(n_items * TAIL_PERCENT))
    hot_items = set(item_id for item_id, _ in sorted_items[:top_k])
    longtail_items = set(item_id for item_id, _ in sorted(sorted_items, key=lambda x: x[1])[:tail_k])

    # 说明：hot_items 取最常见的 top_k 项；longtail_items 则取出现频次最少的 tail_k 项。
    # 这些集合用于把每个用户的商品映射到对应的向量（热门/长尾/整体）。

    # 3. 筛选最终合格用户
    qual_users = []
    for uid in eligible_users:
        items_set = set(user_items.get(uid, []))
        longtail_count = len(items_set & longtail_items)
        has_hot = len(items_set & hot_items) > 0
        if longtail_count >= MIN_LONGTAIL and has_hot:
            qual_users.append(uid)

    # 说明：要求用户至少包含 MIN_LONGTAIL 个长尾商品并且包含至少一个热门商品，
    # 以确保我们能在三类向量中都得到有意义的分布用于相似度比较。

    print(f'  Qualifying users: {len(qual_users):,}')

    # 4. 构建品类向量
    all_categories = sorted(set(category_mapping.values()))
    cat2idx = {cat: i for i, cat in enumerate(all_categories)}
    # 为避免处理过多合格用户导致 OOM/超时：限制参与相似度计算的用户数
    # make sampling deterministic so results can be reproduced
    random.seed(0)
    if len(qual_users) > MAX_USERS_TO_ANALYZE:
        analysis_users = set(random.sample(qual_users, MAX_USERS_TO_ANALYZE))
    else:
        analysis_users = set(qual_users)

    # 精确统计：参与相似度计算的用户一共贡献了多少交互记录（基于收集到的 user_items）
    analysis_users_records = sum(len(user_items.get(uid, [])) for uid in analysis_users)
    # 把参与相似度计算的用户 id 列表保存到独立文件以便事后审计/复现
    users_out_file = os.path.join(out_dir, f'{behavior}_analysis_users.txt')
    try:
        with open(users_out_file, 'w', encoding='utf-8') as uf:
            for uid in sorted(analysis_users):
                uf.write(str(uid) + '\n')
    except Exception:
        # non-fatal — 继续并在报告中写入记录数
        pass

    user_vectors = {}
    for uid in analysis_users:
        items_list = user_items.get(uid, [])
        overall_vec = np.zeros(len(all_categories))
        longtail_vec = np.zeros(len(all_categories))
        hot_vec = np.zeros(len(all_categories))

        for item_id in items_list:
            category_id = category_mapping.get(item_id)
            if category_id is None:
                continue
            if category_id not in cat2idx:
                continue
            cat_idx = cat2idx[category_id]
            overall_vec[cat_idx] += 1
            if item_id in longtail_items:
                longtail_vec[cat_idx] += 1
            if item_id in hot_items:
                hot_vec[cat_idx] += 1

        user_vectors[uid] = {'overall': overall_vec, 'longtail': longtail_vec, 'hot': hot_vec}

    # 统计指标：平均每个参与用户交互过多少（不同的）物品，以及长尾/热门物品对应的交互记录总数
    avg_unique_items_per_user = 0.0
    if user_items:
        total_unique = sum(len(set(v)) for v in user_items.values())
        avg_unique_items_per_user = total_unique / max(1, len(user_items))

    hot_records = sum(cnt for item, cnt in item_counts.items() if item in hot_items)
    longtail_records = sum(cnt for item, cnt in item_counts.items() if item in longtail_items)

    # 额外：选择 SAMPLE_EXAMPLES 个示例用户并构建它们的完整向量（用于输出到与报告相同的文件）
    sample_users_list = []
    if qual_users:
        sample_users_list = random.sample(qual_users, min(len(qual_users), SAMPLE_EXAMPLES))
    elif eligible_users:
        sample_users_list = random.sample(list(eligible_users), min(len(eligible_users), SAMPLE_EXAMPLES))
    else:
        sample_users_list = random.sample(list(user_items.keys()), min(len(user_items), SAMPLE_EXAMPLES))

    sample_vectors = {}
    for uid in sample_users_list:
        vecs = user_vectors.get(uid)
        if vecs is None:
            overall_vec = np.zeros(len(all_categories))
            longtail_vec = np.zeros(len(all_categories))
            hot_vec = np.zeros(len(all_categories))
            for item_id in user_items.get(uid, []):
                category_id = category_mapping.get(item_id)
                if category_id is None or category_id not in cat2idx:
                    continue
                idx = cat2idx[category_id]
                overall_vec[idx] += 1
                if item_id in longtail_items:
                    longtail_vec[idx] += 1
                if item_id in hot_items:
                    hot_vec[idx] += 1
            vecs = {'overall': overall_vec, 'longtail': longtail_vec, 'hot': hot_vec}
        sample_vectors[uid] = vecs

    # 5. 计算相似度
    eps = 1e-12
    cos_ol, cos_oh, cos_hl = [], [], []
    kl_ol, kl_oh, kl_hl = [], [], []
    valid_users = 0
    for uid, vecs in user_vectors.items():
        if (np.sum(vecs['overall']) > 0 and np.sum(vecs['longtail']) > 0 and np.sum(vecs['hot']) > 0):
            overall = softmax(vecs['overall'])
            longtail = softmax(vecs['longtail'])
            hot = softmax(vecs['hot'])
            # cosine 距离转换为相似度
            cos_ol.append(1 - cosine(overall, longtail))
            cos_oh.append(1 - cosine(overall, hot))
            cos_hl.append(1 - cosine(hot, longtail))
            kl_ol.append(entropy(overall + eps, longtail + eps))
            kl_oh.append(entropy(overall + eps, hot + eps))
            kl_hl.append(entropy(hot + eps, longtail + eps))
            valid_users += 1

    # 6. 输出报告
    out_file = os.path.join(out_dir, f'{behavior}.txt')
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(f'Behavior: {behavior}\n')
        f.write(f'Total records (after collecting): {total_records:,}\n')
        f.write(f'Total users: {len(user_items):,}\n')
        f.write(f'Eligible users: {len(eligible_users):,}\n')
        f.write(f'Qualifying users: {len(qual_users):,}\n')
        f.write(f'Valid similarity users: {valid_users:,}\n')
        f.write(f'Total items: {len(item_counts):,}\n')
        f.write(f'Total categories: {len(all_categories):,}\n')
        f.write(f'Hot items: {len(hot_items):,}\n')
        f.write(f'Longtail items: {len(longtail_items):,}\n\n')
        # 额外统计
        f.write(f'Average unique items per collected user: {avg_unique_items_per_user:.2f}\n')
        f.write(f'Hot items total interaction records: {hot_records:,}\n')
        f.write(f'Longtail items total interaction records: {longtail_records:,}\n\n')
        # 写入分析用户贡献的精确交互记录数与用户文件路径
        f.write(f'Analysis users total interaction records: {analysis_users_records:,}\n')
        f.write(f'Analysis users file: {users_out_file}\n\n')

        # 示例用户向量（最多 SAMPLE_EXAMPLES 个），写在同一文件中
        if sample_vectors:
            f.write('=== Sample user vectors ===\n')
            f.write(f'Categories ({len(all_categories)}): {all_categories}\n')
            for uid, vecs in sample_vectors.items():
                overall_list = list(vecs['overall'].astype(int))
                longtail_list = list(vecs['longtail'].astype(int))
                hot_list = list(vecs['hot'].astype(int))
                overall_nz = int(np.count_nonzero(vecs['overall']))
                longtail_nz = int(np.count_nonzero(vecs['longtail']))
                hot_nz = int(np.count_nonzero(vecs['hot']))
                f.write(f'User: {uid}\n')
                f.write('overall: ' + str(overall_list) + '\n')
                f.write(f'overall_nonzero: {overall_nz}\n')
                f.write('longtail: ' + str(longtail_list) + '\n')
                f.write(f'longtail_nonzero: {longtail_nz}\n')
                f.write('hot: ' + str(hot_list) + '\n')
                f.write(f'hot_nonzero: {hot_nz}\n\n')

        if cos_ol:
            f.write('=== Similarity Results ===\n')
            f.write(f'总体-长尾 cos_mean: {np.mean(cos_ol):.4f} kl_mean: {np.mean(kl_ol):.4f}\n')
            f.write(f'总体-热门 cos_mean: {np.mean(cos_oh):.4f} kl_mean: {np.mean(kl_oh):.4f}\n')
            f.write(f'长尾-热门 cos_mean: {np.mean(cos_hl):.4f} kl_mean: {np.mean(kl_hl):.4f}\n')
        else:
            f.write('No valid similarity data computed\n')

    print(f'  Report saved to: {out_file}')

    # 返回一些摘要以便汇总
    return {
        'behavior': behavior,
        'records': total_records,
        'users': len(user_items),
        'items': len(item_counts),
        'qual_users': len(qual_users),
        'valid_similarity_users': valid_users,
        'cos_ol_mean': float(np.mean(cos_ol)) if cos_ol else None,
        'kl_ol_mean': float(np.mean(kl_ol)) if cos_ol else None
    }



def main():
    # 1) 第一遍统计
    behavior_stats = first_pass_counts()

    # 2) 按行为随机采样用户直到接近目标记录数
    sampled = sample_users_by_behavior(behavior_stats)

    # 3) 第二遍只收集被采样用户的交互以节省内存/时间
    collected = second_pass_collect(sampled)

    # 4) 分行为分析并写报告
    summaries = []
    for behavior, behavior_data in collected.items():
        try:
            s = analyze_behavior(behavior, behavior_data)
            if s:
                summaries.append(s)
        except Exception as e:
            print(f'Error analyzing behavior {behavior}: {e}')

    # 汇总写文件
    summary_file = os.path.join(OUT_DIR, 'taobao_analysis_by_behavior_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write('Behavior summary:\n')
        for s in summaries:
            f.write(str(s) + '\n')

    print(f'Summary saved to: {summary_file}')


if __name__ == '__main__':
    main()
