fn main() {
    //let day = std::env::args().nth(1).unwrap_or_else(|| "12".into());
    let day = String::from("9");
    match day.as_str() {
        "1" | "day1" => aoc26::day1(),
        "2" | "day2" => aoc26::day2(),
        "3" | "day3" => aoc26::day3(),
        "4" | "day4" => aoc26::day4(),
        "5" | "day5" => aoc26::day5(),
        "6" | "day6" => aoc26::day6(),
        "7" | "day7" => aoc26::day7(),
        "8" | "day8" => aoc26::day8(),
        "9" | "day9" => aoc26::day9(),
        "10" | "day10" => aoc26::day10(),
        "11" | "day11" => aoc26::day11(),
        "12" | "day12" => aoc26::day12(),
        _ => eprintln!("unknown day"),
    }
}
