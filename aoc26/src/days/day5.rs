use std::collections::HashSet;

fn div(display: usize) -> usize {
    return display / 3;
}

fn digit(d: usize, display: usize) -> usize {
    return display * 10 + d;
}

fn mult(d: usize, display: usize) -> usize {
    return display * d;
}

fn repl(from: &str,to: &str, display: usize) -> usize {
    return display.to_string().replace(from, to).parse().unwrap();
}

fn oct(display: usize) -> usize {
    return format!("{display:o}").parse().unwrap();
}

fn bksp(display: usize) -> usize {
    return display / 10;
}

// returns set of all possible solutions
fn press(depth: usize, display: usize, resolved: &mut HashSet<usize>, p2: bool) -> HashSet<usize> {
    let mut possibilities = HashSet::new();
    if depth == 3 && !p2 {
        return possibilities;
    }

    for fun in [
        div,
        |d| digit(2, d),
        |d| digit(3, d),
        |d| mult(5, d),
        |d| mult(9, d),
        |d| repl("1","9", d),
        |d| repl("0","9", d),
        oct,
        bksp,
    ] {
        let new_display = fun(display);
        if new_display > 9999 || (resolved.contains(&new_display) && p2) {
            continue;
        }
        possibilities.insert(new_display);
        resolved.insert(new_display);
        let dfs_res = press(depth + 1, new_display, resolved, p2);
        possibilities.extend(dfs_res);
    }
    return possibilities;
}

fn part1(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    let res: usize = press(0, 0, &mut memo, false).iter().sum();
    println!("Part 1: {res} {}", memo.iter().sum::<usize>());
}

fn part2(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    let res: usize = press(0, 0, &mut memo, true).iter().sum();
    println!("Part 2: {res} {}",memo.iter().sum::<usize>());
}

pub fn day5() {
    let input = include_str!("../inputs/day5.txt").trim();
    part1(input);
    part2(input);
}
