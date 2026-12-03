from typing import List
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop, heapreplace
from itertools import permutations, accumulate
from math import inf, comb, sqrt, ceil, floor, log, log2, log10
from functools import cache
from math import gcd
from collections import defaultdict, deque

# from sortedcontainers import SortedList
# from itertools import pairwise

Max = lambda x, y: x if x > y else y
Min = lambda x, y: x if x < y else y


# 拓扑排序,注意拓扑排序只能用于有向图,返回值为节点拓扑序列
# 图,入度表,节点
def topo(g, indeg, nodes):
    # 存放拓扑序
    res = []
    # 队列
    q = deque(x for x in nodes if indeg[x] == 0)

    # 利用队列拓扑排序
    while q:
        u = q.popleft()
        res.append(u)
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(res) < len(nodes):
        return None
    return res


# 两次拓扑排序
# leetcode 1203(https://leetcode.cn/problems/sort-items-by-groups-respecting-dependencies/)

# 图,入度表,节点
def topo(g, indeg, nodes):
    # 存放拓扑序
    res = []
    # 队列
    q = deque(x for x in nodes if indeg[x] == 0)

    # 利用队列拓扑排序
    while q:
        u = q.popleft()
        res.append(u)
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(res) < len(nodes):
        return None
    return res

class Solution:
    def sortItems(self, n: int, m: int, group: List[int], beforeItems: List[List[int]]) -> List[int]:
        # t[i]存放第i组的项目,正常有m组,但是由于某些项目可以不属于任何小组,因此额外补上n个小组,方便后续处理
        t = [[] for _ in range(m + n)]
        for i, a in enumerate(group):
            if a < 0:
                a = group[i] = m
                # 小组数量+1
                m += 1
            t[a].append(i)

        # 建图
        # gg存放组
        gg = [[] for _ in range(m)]
        # 组入度表,把组看成整体,方便后续拓扑排序
        indeg_g = [0] * m
        # gi存放项目
        gi = [[] for _ in range(n)]
        # 项目入度表
        indeg_i = [0] * n
        for u, pre in enumerate(beforeItems):
            # 项目u属于哪组
            i = group[u]
            for v in pre:
                # 项目v属于哪组
                j = group[v]
                # u和v属于不同组,组和组之间的依赖关系
                if i != j:
                    gg[j].append(i)
                    indeg_g[i] += 1
                else:
                    gi[v].append(u)
                    indeg_i[u] += 1
        # 以组为单位进行拓扑排序
        w = topo(gg, indeg_g, list(range(m)))
        if w is None:
            return []
        ans = []
        # 对每个组,对组队项目进行拓扑排序
        for i in w:
            res = topo(gi, indeg_i, t[i])
            if res is None:
                return []
            ans += res
        return ans