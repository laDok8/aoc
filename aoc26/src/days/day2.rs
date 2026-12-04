use std::collections::HashMap;

const WAYPOINT: &str = "roygbv";


// from cur state and symbol return traveled len and new state
fn find(find: &char,state: &char) -> (i32,char) {
    let st_i= WAYPOINT.find(*state).unwrap() as i32;
    let sym_i= WAYPOINT.find(*find).unwrap() as i32;
    let len= if sym_i > st_i { sym_i - st_i} else {WAYPOINT.len() as i32 + sym_i - st_i};

    return (len,*find);
}

fn part1(_input: &str) {
    let mut acc = 0;
    let mut cur_state = WAYPOINT.chars().nth(0).unwrap();
    for c in _input.chars() {
        let len;
        let n_state;
        (len,n_state) = find(&c, &cur_state);
        acc += len;
        cur_state = n_state;
    }

    println!("part 1: {}", acc);
}

fn part2(_input: &str) {
    let mut occurences: HashMap<char,usize> = HashMap::new();
    for c in _input.chars() {
        occurences.entry(c).and_modify(|e| *e += 1).or_insert(1);
    }

    let mut cur_state = WAYPOINT.chars().nth(0).unwrap();
    let mut final_str = String::new();
    while occurences.keys().len() != 0 {
        let len = occurences.get(&cur_state).unwrap();
        final_str.push_str(&cur_state.to_string().repeat(*len));
        occurences.remove(&cur_state);
        // find next char
        let mut cur_idx = WAYPOINT.find(cur_state).unwrap();
        for i in 1 .. WAYPOINT.len() {
            let search_idx = (cur_idx + i) % WAYPOINT.len();
            let search_char = WAYPOINT.chars().nth(search_idx).unwrap();
            if occurences.contains_key(&search_char) {
                cur_state = search_char;
            }
        }
    }
    part1(&final_str);
}

pub fn day2() {
    let input = include_str!("../inputs/day2.txt").trim();
    part1(input);
    part2(input);
}
