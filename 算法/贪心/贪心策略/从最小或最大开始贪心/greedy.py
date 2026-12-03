from typing import List, Optional
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop, heapreplace
from itertools import permutations, accumulate
from math import inf, comb, sqrt, ceil, floor, log, log2, log10
from functools import cache
from math import gcd, isqrt
from collections import defaultdict, deque, Counter

# from sortedcontainers import SortedList
# from itertools import pairwise

fmax = lambda x, y: x if x > y else y
fmin = lambda x, y: x if x < y else y

# leetcode 3947(https://leetcode.cn/problems/maximum-number-of-items-from-sale-ii/description/)
# 从最小/最大开始贪心
class Solution:
    def maximumSaleItems(self, items: List[List[int]], budget: int) -> int:
        n = len(items)
        cnt_f = [0] * (n + 1)
        mn = inf
        for f, p in items:
            cnt_f[f] += 1
            mn = min(mn, p)
        cnt_m = [0] * (n + 1)
        a = []
        for f, p in items:
            if p >= mn * 2:
                continue
            if cnt_m[f] == 0:
                for j in range(f, n + 1, f):
                    cnt_m[f] += cnt_f[j]
            cnt = cnt_m[f] - 1
            if cnt > 0:
                a.append((p, cnt))

        a.sort(key=lambda t: t[0])
        ans = 0
        for p, cnt in a:
            if budget < p:
                break
            c = min(cnt, budget // p)
            budget -= p * c
            ans += c * 2
        return ans + budget // mn