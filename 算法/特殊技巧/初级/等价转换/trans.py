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

# leetcode 453(https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/)
#等价转换
#本体中,将n-1个数+1相当于将1个数-1
class Solution:
    def minMoves(self, nums: list[int]) -> int:
        return sum(nums)-len(nums)*min(nums)
