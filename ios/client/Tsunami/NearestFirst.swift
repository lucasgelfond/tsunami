/// The places of a list in the order of their distance from one of them: 3, 4, 2, 5, 1, 6, 0.
enum NearestFirst {
    static func order(count: Int, from start: Int) -> [Int] {
        (0..<count).sorted { a, b in
            let (near, far) = (abs(a - start), abs(b - start))
            return near == far ? a > b : near < far
        }
    }
}
