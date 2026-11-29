"""The tie order of Godot 3.6 Array.sort_custom, for battle initialization.

Adapted from Godot Engine 3.6-stable core/sort_array.h.
Copyright (c) 2014-present Godot Engine contributors.
Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""


def sort_custom(values, key):
    """Sort in place by an integer key, including native ordering among ties."""
    if len(values) < 2:
        return
    if len(values) <= 16:
        values.sort(key=key)
        return
    pairs = [(key(value), value) for value in values]

    def adjust_heap(first, hole, length, value):
        start = hole
        right = 2 * hole + 2
        while right < length:
            child = right - (pairs[first + right][0] < pairs[first + right - 1][0])
            pairs[first + hole] = pairs[first + child]
            hole = child
            right = 2 * hole + 2
        if right == length:
            pairs[first + hole] = pairs[first + right - 1]
            hole = right - 1
        while hole > start:
            parent = (hole - 1) // 2
            if pairs[first + parent][0] >= value[0]:
                break
            pairs[first + hole] = pairs[first + parent]
            hole = parent
        pairs[first + hole] = value

    def heap_sort(first, last):
        length = last - first
        for hole in range((length - 2) // 2, -1, -1):
            adjust_heap(first, hole, length, pairs[first + hole])
        for end in range(last - 1, first, -1):
            value = pairs[end]
            pairs[end] = pairs[first]
            adjust_heap(first, 0, end - first, value)

    def partition(first, last, depth):
        while last - first > 16:
            if not depth:
                heap_sort(first, last)
                return
            depth -= 1
            pivot = sorted((pairs[first][0], pairs[(first + last) // 2][0], pairs[last - 1][0]))[1]
            lo, hi = first, last
            while True:
                while pairs[lo][0] < pivot:
                    lo += 1
                hi -= 1
                while pivot < pairs[hi][0]:
                    hi -= 1
                if lo >= hi:
                    break
                pairs[lo], pairs[hi] = pairs[hi], pairs[lo]
                lo += 1
            partition(lo, last, depth)
            last = lo

    partition(0, len(pairs), (len(pairs).bit_length() - 1) * 2)
    # After partitioning, native insertion is stable relative to the new order.
    pairs.sort(key=lambda pair: pair[0])
    values[:] = [value for _, value in pairs]
