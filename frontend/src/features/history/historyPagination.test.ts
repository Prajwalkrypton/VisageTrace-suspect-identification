import { describe, it, expect } from "vitest";

function calculatePagination(total: number, page: number, limit: number) {
  const totalPages = Math.max(1, Math.ceil(total / limit));
  const clampedPage = Math.min(totalPages, Math.max(1, page));
  const offset = (clampedPage - 1) * limit;
  const startItem = total > 0 ? offset + 1 : 0;
  const endItem = Math.min(clampedPage * limit, total);

  return { totalPages, page: clampedPage, offset, startItem, endItem };
}

describe("History & Gallery Pagination Math", () => {
  it("computes single page for zero or few items", () => {
    const empty = calculatePagination(0, 1, 20);
    expect(empty.totalPages).toBe(1);
    expect(empty.offset).toBe(0);
    expect(empty.startItem).toBe(0);
    expect(empty.endItem).toBe(0);

    const few = calculatePagination(5, 1, 20);
    expect(few.totalPages).toBe(1);
    expect(few.startItem).toBe(1);
    expect(few.endItem).toBe(5);
  });

  it("computes offsets and item ranges across multiple pages", () => {
    // 45 items, 20 per page -> 3 pages
    const page1 = calculatePagination(45, 1, 20);
    expect(page1.totalPages).toBe(3);
    expect(page1.offset).toBe(0);
    expect(page1.startItem).toBe(1);
    expect(page1.endItem).toBe(20);

    const page2 = calculatePagination(45, 2, 20);
    expect(page2.offset).toBe(20);
    expect(page2.startItem).toBe(21);
    expect(page2.endItem).toBe(40);

    const page3 = calculatePagination(45, 3, 20);
    expect(page3.offset).toBe(40);
    expect(page3.startItem).toBe(41);
    expect(page3.endItem).toBe(45);
  });

  it("clamps invalid page indices gracefully", () => {
    const negative = calculatePagination(100, -5, 20);
    expect(negative.page).toBe(1);
    expect(negative.offset).toBe(0);

    const over = calculatePagination(100, 999, 20);
    expect(over.page).toBe(5);
    expect(over.offset).toBe(80);
  });
});

