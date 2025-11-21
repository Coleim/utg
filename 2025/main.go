package main

import (
	"bufio"
	"container/heap"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

// ---------------- Types ----------------
type Cell struct {
	regionId    int
	typ         int // 0=plains, 1=river, 2=mountain, 3=POI
	x, y        int
	trackOwner  int // -1=none, 0/1=player, 2=neutral
	instability int
	inked       int // 1 if inked out
	partStr     string
}

type Town struct {
	id      int
	x, y    int
	desired []int // list of desired connection town IDs
	rawDes  string
}

type PQItem struct {
	idx             int
	f               int // f = g + h
	g               int
	manhattanToDest int // distance to destination (for tiebreaking)
	dirPriority     int
	creationOrder   int
}

type PriorityQueue []PQItem

func (pq PriorityQueue) Len() int { return len(pq) }
func (pq PriorityQueue) Less(i, j int) bool {
	if pq[i].f != pq[j].f {
		return pq[i].f < pq[j].f
	}
	// Tiebreaker: prefer track closer to destination (lower manhattan distance)
	if pq[i].manhattanToDest != pq[j].manhattanToDest {
		return pq[i].manhattanToDest < pq[j].manhattanToDest
	}
	// Then by direction priority
	if pq[i].dirPriority != pq[j].dirPriority {
		return pq[i].dirPriority < pq[j].dirPriority
	}
	return pq[i].creationOrder < pq[j].creationOrder
}
func (pq PriorityQueue) Swap(i, j int)       { pq[i], pq[j] = pq[j], pq[i] }
func (pq *PriorityQueue) Push(x interface{}) { *pq = append(*pq, x.(PQItem)) }
func (pq *PriorityQueue) Pop() interface{} {
	old := *pq
	n := len(old)
	item := old[n-1]
	*pq = old[0 : n-1]
	return item
}

type ConnectionScore struct {
	srcTown   int
	dstTown   int
	score     float64
	cost      int
	gain      int // potential score gain (our tracks in path)
	enemyGain int // potential enemy gain if they use our tracks
	path      []int
	pathCost  int
}

// ---------------- Globals ----------------
var (
	scanner              *bufio.Scanner
	myId                 int
	width                int
	height               int
	cellsCount           int
	cells                []Cell
	towns                []Town
	ourTracks            map[int]bool      // track cells we've built for quick lookup
	targetDisruptRegion  int               // region we're currently disrupting (-1 if none)
	safeConnectionPairs  []ConnectionScore // Pre-calculated safe connections (adjacent regions)
	safeConnectionsBuilt map[string]bool   // Track which safe connections we've completed
)

const (
	PAINT_PER_TURN = 3
	minTerrainCost = 1
)

var terrainCost = map[int]int{
	0: 1, // plains
	1: 2, // river
	2: 3, // mountain
	3: 3, // POI
}

// ---------------- Input helpers ----------------
func nextToken() string {
	if scanner.Scan() {
		return scanner.Text()
	}
	return ""
}

func nextInt() int {
	s := nextToken()
	v, _ := strconv.Atoi(s)
	return v
}

func idx(x, y int) int {
	return y*width + x
}

func inBounds(x, y int) bool {
	return x >= 0 && x < width && y >= 0 && y < height
}

func manhattan(x1, y1, x2, y2 int) int {
	dx := x1 - x2
	if dx < 0 {
		dx = -dx
	}
	dy := y1 - y2
	if dy < 0 {
		dy = -dy
	}
	return dx + dy
}

func costAt(i int) int {
	if cells[i].inked == 1 {
		return 1 << 28
	}
	// NEW: Treat high instability regions as impassable
	if cells[i].instability >= 4 {
		return 1 << 28
	}
	return terrainCost[cells[i].typ]
}

// ---------------- A* pathfinding (modified to exclude instability >= 3) ----------------
func astar(sx, sy, tx, ty int) (int, []int) {
	N := cellsCount
	start := idx(sx, sy)
	target := idx(tx, ty)

	g := make([]int, N)
	for i := 0; i < N; i++ {
		g[i] = 1 << 28
	}
	prev := make([]int, N)
	for i := 0; i < N; i++ {
		prev[i] = -1
	}
	g[start] = 0

	pq := &PriorityQueue{}
	heap.Init(pq)
	startH := manhattan(sx, sy, tx, ty) * minTerrainCost
	heap.Push(pq, PQItem{idx: start, f: startH, g: 0, manhattanToDest: manhattan(sx, sy, tx, ty), dirPriority: 0, creationOrder: 0})

	visited := make([]bool, N)
	creationOrder := 1

	for pq.Len() > 0 {
		it := heap.Pop(pq).(PQItem)
		u := it.idx
		if visited[u] {
			continue
		}
		visited[u] = true
		if u == target {
			break
		}
		ux := u % width
		uy := u / width
		// Directions: N, E, S, W (priority order)
		for dirIdx, d := range [][2]int{{0, -1}, {1, 0}, {0, 1}, {-1, 0}} {
			nx, ny := ux+d[0], uy+d[1]
			if !inBounds(nx, ny) {
				continue
			}
			v := idx(nx, ny)
			// Skip inked cells or high instability cells
			if cells[v].inked == 1 || cells[v].instability >= 4 {
				continue
			}
			// Check if it's a town
			isTown := false
			for _, t := range towns {
				if t.x == nx && t.y == ny {
					isTown = true
					break
				}
			}
			stepCost := 0
			if !isTown {
				stepCost = costAt(v)
			}
			newG := g[u] + stepCost
			if newG < g[v] {
				g[v] = newG
				prev[v] = u
				h := manhattan(nx, ny, tx, ty) * minTerrainCost
				f := newG + h
				mdist := manhattan(nx, ny, tx, ty)
				heap.Push(pq, PQItem{idx: v, f: f, g: newG, manhattanToDest: mdist, dirPriority: dirIdx, creationOrder: creationOrder})
				creationOrder++
			}
		}
	}

	if g[target] >= 1<<27 {
		return 1 << 30, nil
	}
	path := []int{}
	for cur := target; cur != -1; cur = prev[cur] {
		path = append([]int{cur}, path...)
		if cur == start {
			break
		}
	}
	return g[target], path
}

// ---------------- Connectivity test ----------------
func connectionExists(sx, sy, tx, ty int) bool {
	N := cellsCount
	visited := make([]bool, N)
	start := idx(sx, sy)
	visited[start] = true
	q := []int{start}
	for len(q) > 0 {
		u := q[0]
		q = q[1:]
		ux := u % width
		uy := u / width
		if ux == tx && uy == ty {
			return true
		}
		for _, d := range [][2]int{{0, -1}, {1, 0}, {0, 1}, {-1, 0}} {
			nx, ny := ux+d[0], uy+d[1]
			if !inBounds(nx, ny) {
				continue
			}
			i := idx(nx, ny)
			if visited[i] {
				continue
			}
			pass := false
			// Check if it's a town
			for _, t := range towns {
				if t.x == nx && t.y == ny {
					pass = true
					break
				}
			}
			if !pass {
				to := cells[i].trackOwner
				if to == myId || to == 2 {
					pass = true
				}
			}
			if pass && cells[i].inked == 0 {
				visited[i] = true
				q = append(q, i)
			}
		}
	}
	return false
}

// ---------------- Connection scoring ----------------
func scoreConnection(srcTown, dstTown Town, path []int, pathCost int) ConnectionScore {
	// Count how many tracks in path are already owned by us or anyone else (reusable)
	// Also calculate the actual cost we need to pay (only for cells without tracks)
	ourTracks := 0
	reusableTracks := 0 // Tracks owned by opponent or neutral
	actualCost := 0
	isDisrupted := false
	poiCount := 0      // Count Points of Interest in the path
	unstableCells := 0 // Count cells in regions with instability >= 2

	// Track connected towns
	connectedTowns := make(map[int]bool) // Map of town IDs connected by our tracks

	// Initialize gain to track potential gain from enemy tracks
	gain := ourTracks
	enemyGain := 0 // Track how much the enemy could gain by using our tracks

	// Update gain calculation to reflect continuing enemy tracks
	for _, p := range path {
		isTownCell := false
		for _, t := range towns {
			if t.x == (p%width) && t.y == (p/width) {
				isTownCell = true
				break
			}
		}
		if isTownCell {
			continue
		}

		// Check if this is a Point of Interest (type 3)
		if cells[p].typ == 3 {
			poiCount++
		}

		// Check if this cell is in an unstable region (instability >= 2)
		if cells[p].instability >= 2 {
			unstableCells++
		}

		if cells[p].trackOwner == myId {
			ourTracks++
			// Enemy could potentially use our existing tracks
			enemyGain++
		} else if cells[p].trackOwner == -1 {
			// Empty cell - we need to pay to paint it
			actualCost += costAt(p)
			// Once we paint it, enemy could use it too
			enemyGain++
		} else if cells[p].trackOwner == 1-myId {
			// Enemy track: we cannot paint over it, but we can continue it
			gain++ // Increment gain for extending enemy tracks
		}
	}

	// Adjust actual cost to exclude reusable tracks
	actualCost -= reusableTracks
	if actualCost <= 0 {
		actualCost = 0 // Ensure cost doesn't go negative
	}

	// If disrupted, mark the connection as invalid
	if isDisrupted {
		connectedTowns[srcTown.id] = false
		connectedTowns[dstTown.id] = false
		return ConnectionScore{}
	}

	// If cost is zero, skip the connection
	if actualCost == 0 {
		return ConnectionScore{}
	}

	connectedTowns[srcTown.id] = true
	connectedTowns[dstTown.id] = true

	// Score formula:
	// - Higher gain (our tracks already in path) is good
	// - Lower actual cost (cells we need to paint) is good
	// - Lower enemy gain (tracks enemy can reuse) is good
	// - Bonus for paths that go through Points of Interest (side quest)
	// - Penalty for paths through unstable regions (instability >= 2)
	// Adjust scoring formula to prioritize lower costs more aggressively
	costWeight := 20.0      // Increased weight for cost penalty
	gainWeight := 10.0      // Weight for gain from our tracks
	enemyGainWeight := 5.0  // Weight for enemy gain penalty (lower than cost, but still significant)
	poiBonus := 1000.0      // Bonus for each POI in the path (side quest objective)
	unstablePenalty := 50.0 // Penalty for each cell in unstable region (avoid risky areas)
	score := float64(gain)*gainWeight - float64(actualCost)*costWeight - float64(enemyGain)*enemyGainWeight + float64(poiCount)*poiBonus - float64(unstableCells)*unstablePenalty

	// Add a bonus for connections with very low cost
	if actualCost <= 3 {
		score += 50.0 // Small bonus for very low-cost connections
	}

	return ConnectionScore{
		srcTown:   srcTown.id,
		dstTown:   dstTown.id,
		score:     score,
		cost:      actualCost, // Use actual cost instead of pathCost
		gain:      gain,
		enemyGain: enemyGain,
		path:      path,
		pathCost:  pathCost, // Keep original for reference
	}
}

// ---------------- Evaluate all town pairs ----------------
func evaluateAllConnections() []ConnectionScore {
	scores := []ConnectionScore{}

	for _, src := range towns {
		for _, dstId := range src.desired {
			// Find destination town
			var dst Town
			found := false
			for _, t := range towns {
				if t.id == dstId {
					dst = t
					found = true
					break
				}
			}
			if !found {
				continue
			}

			// Skip if already connected
			if connectionExists(src.x, src.y, dst.x, dst.y) {
				continue
			}

			// Find path
			cost, path := astar(src.x, src.y, dst.x, dst.y)
			if path == nil || cost >= 1<<27 {
				continue
			}

			// Score this connection
			cs := scoreConnection(src, dst, path, cost)

			// Skip invalid connections (empty ConnectionScore has srcTown == dstTown == 0)
			if cs.cost == 0 && cs.gain == 0 && cs.score == 0 {
				continue
			}

			// Also skip connections from a town to itself
			if cs.srcTown == cs.dstTown {
				continue
			}

			scores = append(scores, cs)
		}
	}

	// Sort by score descending (best first)
	sort.Slice(scores, func(i, j int) bool {
		return scores[i].score > scores[j].score
	})

	return scores
}

// ---------------- Paint from both ends ----------------
func paintFromBothEnds(path []int, srcX, srcY, dstX, dstY int, budget int) []string {
	actions := []string{}
	if budget <= 0 || path == nil || len(path) == 0 {
		return actions
	}

	// Build list of cells in path that need painting (not towns, not already owned, not inked)
	type paintTarget struct {
		cellIdx int
		cost    int
		fromSrc int // distance from source
		fromDst int // distance from destination
	}
	targets := []paintTarget{}

	for i, p := range path {
		// Skip town cells
		isTownCell := false
		for _, t := range towns {
			if t.x == (p%width) && t.y == (p/width) {
				isTownCell = true
				break
			}
		}
		if isTownCell {
			continue
		}

		// Skip if already owned or inked
		if cells[p].trackOwner != -1 || cells[p].inked == 1 {
			continue
		}

		c := costAt(p)
		if c >= 1<<27 {
			continue
		}

		// Calculate distance from both ends
		fromSrc := i
		fromDst := len(path) - 1 - i

		targets = append(targets, paintTarget{
			cellIdx: p,
			cost:    c,
			fromSrc: fromSrc,
			fromDst: fromDst,
		})
	}

	// Alternate painting from both ends
	// Sort targets by closeness to source first, then destination
	paintFromSrcFirst := true
	painted := 0

	for budget > 0 && len(targets) > 0 {
		// Find best candidate based on current direction
		bestIdx := -1
		bestDist := 1 << 30

		for i, t := range targets {
			dist := t.fromSrc
			if !paintFromSrcFirst {
				dist = t.fromDst
			}

			if dist < bestDist && t.cost <= budget {
				bestDist = dist
				bestIdx = i
			}
		}

		if bestIdx == -1 {
			// No affordable target from this direction, try other direction
			paintFromSrcFirst = !paintFromSrcFirst

			// Try again
			for i, t := range targets {
				dist := t.fromSrc
				if !paintFromSrcFirst {
					dist = t.fromDst
				}

				if dist < bestDist && t.cost <= budget {
					bestDist = dist
					bestIdx = i
				}
			}

			if bestIdx == -1 {
				break // Can't afford anything
			}
		}

		// Paint this target
		t := targets[bestIdx]
		x := t.cellIdx % width
		y := t.cellIdx / width
		actions = append(actions, fmt.Sprintf("PLACE_TRACKS %d %d", x, y))
		budget -= t.cost
		cells[t.cellIdx].trackOwner = myId // optimistic update
		painted++

		// Remove this target
		targets = append(targets[:bestIdx], targets[bestIdx+1:]...)

		// Alternate direction
		paintFromSrcFirst = !paintFromSrcFirst
	}

	return actions
}

// ---------------- Unstable region detection and repair ----------------
type RepairPath struct {
	srcTown    int
	dstTown    int
	repairFrom int // cell index to start repair from
	newPath    []int
	cost       int
}

func findConnectionsNeedingRepair() []RepairPath {
	repairs := []RepairPath{}

	// Check each active connection to see if it passes through unstable regions
	for _, src := range towns {
		for _, dstId := range src.desired {
			// Find destination town
			var dst Town
			found := false
			for _, t := range towns {
				if t.id == dstId {
					dst = t
					found = true
					break
				}
			}
			if !found {
				continue
			}

			// Skip if not connected yet
			if !connectionExists(src.x, src.y, dst.x, dst.y) {
				continue
			}

			// Get current path
			cost, path := astar(src.x, src.y, dst.x, dst.y)
			if path == nil || cost >= 1<<27 {
				continue
			}

			// Check if path passes through unstable regions (instability >= 1)
			unstableCells := []int{}
			for _, p := range path {
				// Skip town cells
				isTownCell := false
				for _, t := range towns {
					if t.x == (p%width) && t.y == (p/width) {
						isTownCell = true
						break
					}
				}
				if isTownCell {
					continue
				}

				// Check if this cell's region has instability >= 1 and we own the track
				if cells[p].instability >= 1 && cells[p].trackOwner == myId {
					unstableCells = append(unstableCells, p)
				}
			}

			if len(unstableCells) == 0 {
				continue // This connection is safe
			}

			// Find the closest of our tracks to the unstable region
			// We'll rebuild from there
			repairFromCell := -1
			minDistToUnstable := 1 << 30

			for _, p := range path {
				// Skip town cells
				isTownCell := false
				for _, t := range towns {
					if t.x == (p%width) && t.y == (p/width) {
						isTownCell = true
						break
					}
				}
				if isTownCell {
					continue
				}

				// Only consider our own stable tracks
				if cells[p].trackOwner != myId || cells[p].instability >= 1 {
					continue
				}

				// Find distance to nearest unstable cell
				px := p % width
				py := p / width
				for _, u := range unstableCells {
					ux := u % width
					uy := u / width
					dist := manhattan(px, py, ux, uy)
					if dist < minDistToUnstable {
						minDistToUnstable = dist
						repairFromCell = p
					}
				}
			}

			if repairFromCell == -1 {
				continue // Can't find a safe starting point
			}

			// Try to find alternative path from repairFromCell to destination
			// that avoids the unstable regions
			repairX := repairFromCell % width
			repairY := repairFromCell / width
			repairCost, repairPath := astar(repairX, repairY, dst.x, dst.y)

			if repairPath != nil && repairCost < 1<<27 {
				// Check if this new path avoids the unstable regions
				avoidsUnstable := true
				for _, p := range repairPath {
					for _, u := range unstableCells {
						if p == u {
							avoidsUnstable = false
							break
						}
					}
					if !avoidsUnstable {
						break
					}
				}

				if avoidsUnstable {
					repairs = append(repairs, RepairPath{
						srcTown:    src.id,
						dstTown:    dst.id,
						repairFrom: repairFromCell,
						newPath:    repairPath,
						cost:       repairCost,
					})
				}
			}
		}
	}

	// Sort by urgency: highest instability first
	sort.Slice(repairs, func(i, j int) bool {
		// Find max instability in each repair's original path
		maxInstI := 0
		for _, p := range repairs[i].newPath {
			if cells[p].instability > maxInstI {
				maxInstI = cells[p].instability
			}
		}
		maxInstJ := 0
		for _, p := range repairs[j].newPath {
			if cells[p].instability > maxInstJ {
				maxInstJ = cells[p].instability
			}
		}
		return maxInstI > maxInstJ
	})

	return repairs
}

// ---------------- Disruption ----------------
type DisruptionScore struct {
	regionId        int
	score           float64
	oppConnections  int // Number of opponent connections passing through
	ourConnections  int // Number of our connections passing through
	instability     int
	connectionNames []string // For debugging
}

func pickRegionToDisrupt() int {
	// First check if we have an ongoing disruption target
	if targetDisruptRegion != -1 {
		// Check if this region is now inked (disruption complete)
		regionInked := false

		for i := 0; i < cellsCount; i++ {
			if cells[i].regionId == targetDisruptRegion && cells[i].inked == 1 {
				regionInked = true
				break
			}
		}

		if !regionInked {
			// Continue disrupting the same region
			fmt.Fprintf(os.Stderr, "Disruption: Continue targeting Region %d (not yet inked)\n", targetDisruptRegion)
			return targetDisruptRegion
		} else {
			// Region is now inked, clear the target
			fmt.Fprintf(os.Stderr, "Disruption: Region %d is now INKED - disruption complete!\n", targetDisruptRegion)
			targetDisruptRegion = -1
		}
	}

	// Build a set of regionIds that contain towns (cannot be disrupted)
	townRegions := make(map[int]bool)
	for _, t := range towns {
		townCellIdx := idx(t.x, t.y)
		townRegionId := cells[townCellIdx].regionId
		townRegions[townRegionId] = true
	}

	// Analyze existing connections from partOfActiveConnections
	// Collect all unique town pairs
	townPairs := make(map[string]bool)
	for i := 0; i < cellsCount; i++ {
		if cells[i].partStr == "x" || cells[i].partStr == "" {
			continue
		}
		// Parse town pairs like "1-2,1-3,4-7"
		pairs := strings.Split(cells[i].partStr, ",")
		for _, pair := range pairs {
			pair = strings.TrimSpace(pair)
			if pair != "" {
				townPairs[pair] = true
			}
		}
	}

	// Track which regions are used by which connections and who dominates
	type ConnectionInfo struct {
		townPair      string
		ourTracks     int
		enemyTracks   int
		neutralTracks int
		regionsUsed   map[int]bool
	}

	connections := []ConnectionInfo{}

	// Analyze each town pair connection
	for pairStr := range townPairs {
		parts := strings.Split(pairStr, "-")
		if len(parts) != 2 {
			continue
		}
		townId1, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
		townId2, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
		if err1 != nil || err2 != nil {
			continue
		}

		// Find the towns
		var town1, town2 Town
		found1, found2 := false, false
		for _, t := range towns {
			if t.id == townId1 {
				town1 = t
				found1 = true
			}
			if t.id == townId2 {
				town2 = t
				found2 = true
			}
		}
		if !found1 || !found2 {
			continue
		}

		// Get the actual path between these towns
		cost, path := astar(town1.x, town1.y, town2.x, town2.y)
		if path == nil || cost >= 1<<27 {
			continue
		}

		// Count track ownership along the path and track regions
		ourTrackCount := 0
		enemyTrackCount := 0
		neutralTrackCount := 0
		regionsInPath := make(map[int]bool)

		for _, p := range path {
			// Skip town cells
			isTownCell := false
			for _, t := range towns {
				if t.x == (p%width) && t.y == (p/width) {
					isTownCell = true
					break
				}
			}
			if isTownCell {
				continue
			}

			// Track which regions this path uses
			regionId := cells[p].regionId
			if !townRegions[regionId] {
				regionsInPath[regionId] = true
			}

			if cells[p].trackOwner == myId {
				ourTrackCount++
			} else if cells[p].trackOwner == 1-myId {
				enemyTrackCount++
			} else if cells[p].trackOwner == 2 {
				neutralTrackCount++
			}
		}

		connections = append(connections, ConnectionInfo{
			townPair:      pairStr,
			ourTracks:     ourTrackCount,
			enemyTracks:   enemyTrackCount,
			neutralTracks: neutralTrackCount,
			regionsUsed:   regionsInPath,
		})
	}

	// Now score regions based on which connections pass through them
	regionScores := make(map[int]*DisruptionScore)

	fmt.Fprintf(os.Stderr, "\n=== DISRUPTION ANALYSIS ===\n")

	for _, conn := range connections {
		// Skip connections where we have equal or more tracks than enemy
		if conn.ourTracks >= conn.enemyTracks {
			fmt.Fprintf(os.Stderr, "Connection %s: SKIP - equal/more tracks (our=%d, enemy=%d)\n",
				conn.townPair, conn.ourTracks, conn.enemyTracks)
			continue
		}

		// This is an enemy-dominated connection - regions in this path are disruption targets
		fmt.Fprintf(os.Stderr, "Connection %s: ENEMY DOMINATES (our=%d, enemy=%d) - considering regions for disruption\n",
			conn.townPair, conn.ourTracks, conn.enemyTracks)

		for regionId := range conn.regionsUsed {
			fmt.Fprintf(os.Stderr, "  -> Region %d is part of this connection\n", regionId)

			if regionScores[regionId] == nil {
				instab := 0
				for i := 0; i < cellsCount; i++ {
					if cells[i].regionId == regionId {
						instab = cells[i].instability
						break
					}
				}
				regionScores[regionId] = &DisruptionScore{
					regionId:        regionId,
					instability:     instab,
					connectionNames: []string{},
				}
			}

			// Count this as an enemy connection passing through
			regionScores[regionId].oppConnections++
			regionScores[regionId].connectionNames = append(regionScores[regionId].connectionNames, conn.townPair)
		}
	}

	// Check if we also use these regions
	for _, conn := range connections {
		// Only count connections where we dominate or tie
		if conn.ourTracks < conn.enemyTracks {
			continue
		}

		for regionId := range conn.regionsUsed {
			// Only increment if this region is being considered for disruption
			// (i.e., it was added because an enemy connection uses it)
			if regionScores[regionId] != nil {
				regionScores[regionId].ourConnections++
				fmt.Fprintf(os.Stderr, "Connection %s: WE DOMINATE/TIE (our=%d, enemy=%d) - also uses Region %d\n",
					conn.townPair, conn.ourTracks, conn.enemyTracks, regionId)
			}
		}
	}

	// Select best disruption target
	candidates := []DisruptionScore{}
	for _, data := range regionScores {
		// Skip regions with no opponent connections
		if data.oppConnections == 0 {
			continue
		}

		// Skip regions where we have equal or more connections than opponent
		if data.ourConnections >= data.oppConnections {
			fmt.Fprintf(os.Stderr, "Region %d: SKIP - equal/more connections (our=%d, opp=%d) - would hurt us\n",
				data.regionId, data.ourConnections, data.oppConnections)
			continue
		}

		// Score based on connection advantage for opponent
		connectionAdvantage := data.oppConnections - data.ourConnections
		score := float64(connectionAdvantage) * 100.0

		data.score = score
		fmt.Fprintf(os.Stderr, "Region %d: Score=%.1f (oppConn=%d, ourConn=%d, advantage=%d) %v\n",
			data.regionId, score, data.oppConnections, data.ourConnections, connectionAdvantage, data.connectionNames)
		candidates = append(candidates, *data)
	}

	if len(candidates) == 0 {
		fmt.Fprintf(os.Stderr, "Disruption: No good targets found\n")
		return -1
	}

	// Sort by score descending (best first)
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})

	best := candidates[0]

	// Don't disrupt if score is too low
	if best.score < 50.0 {
		fmt.Fprintf(os.Stderr, "Disruption: Best target Region %d has too low score (%.1f) - not worth disrupting\n",
			best.regionId, best.score)
		return -1
	}

	// Set this as our ongoing disruption target
	targetDisruptRegion = best.regionId

	fmt.Fprintf(os.Stderr, "Disruption: NEW TARGET Region %d (score=%.1f, oppConn=%d, ourConn=%d, connections=%v)\n",
		best.regionId, best.score, best.oppConnections, best.ourConnections, best.connectionNames)

	return best.regionId
}

// ---------------- Safe Connection Detection ----------------
// Identifies town pairs in adjacent regions that can never be disrupted
func findSafeConnections() []ConnectionScore {
	safeConns := []ConnectionScore{}

	// Build a map of region adjacencies
	adjacentRegions := make(map[int]map[int]bool)

	for i := 0; i < cellsCount; i++ {
		x := i % width
		y := i / width
		regionId := cells[i].regionId

		if adjacentRegions[regionId] == nil {
			adjacentRegions[regionId] = make(map[int]bool)
		}

		// Check all 4 neighbors
		for _, d := range [][2]int{{0, -1}, {1, 0}, {0, 1}, {-1, 0}} {
			nx, ny := x+d[0], y+d[1]
			if !inBounds(nx, ny) {
				continue
			}
			neighborIdx := idx(nx, ny)
			neighborRegion := cells[neighborIdx].regionId

			if neighborRegion != regionId {
				adjacentRegions[regionId][neighborRegion] = true
			}
		}
	}

	// Now check each town pair to see if they're in adjacent regions
	for _, src := range towns {
		srcCellIdx := idx(src.x, src.y)
		srcRegion := cells[srcCellIdx].regionId

		for _, dstId := range src.desired {
			// Find destination town
			var dst Town
			found := false
			for _, t := range towns {
				if t.id == dstId {
					dst = t
					found = true
					break
				}
			}
			if !found {
				continue
			}

			dstCellIdx := idx(dst.x, dst.y)
			dstRegion := cells[dstCellIdx].regionId

			// Check if regions are adjacent
			if adjacentRegions[srcRegion][dstRegion] {
				// This is a safe connection - calculate path
				cost, path := astar(src.x, src.y, dst.x, dst.y)
				if path != nil && cost < 1<<27 {
					cs := scoreConnection(src, dst, path, cost)
					if cs.cost > 0 {
						// Boost score significantly for safe connections
						cs.score += 1000.0
						safeConns = append(safeConns, cs)
						fmt.Fprintf(os.Stderr, "SAFE CONNECTION: Town%d (R%d) to Town%d (R%d) - adjacent regions, cannot be disrupted!\n",
							src.id, srcRegion, dst.id, dstRegion)
					}
				}
			}
		}
	}

	// Sort by score descending
	sort.Slice(safeConns, func(i, j int) bool {
		return safeConns[i].score > safeConns[j].score
	})

	return safeConns
}

// ---------------- Main ----------------
func main() {
	scanner = bufio.NewScanner(os.Stdin)
	scanner.Split(bufio.ScanWords)
	buf := make([]byte, 30*1024*1024)
	scanner.Buffer(buf, len(buf))

	// Initialization
	myId = nextInt()
	width = nextInt()
	height = nextInt()
	cellsCount = width * height
	cells = make([]Cell, cellsCount)
	ourTracks = make(map[int]bool)
	targetDisruptRegion = -1
	safeConnectionsBuilt = make(map[string]bool)
	for i := 0; i < cellsCount; i++ {
		r := nextInt()
		typ := nextInt()
		cells[i].regionId = r
		cells[i].typ = typ
		cells[i].x = i % width
		cells[i].y = i / width
		cells[i].trackOwner = -1
	}

	townCount := nextInt()
	towns = make([]Town, 0, townCount)
	for i := 0; i < townCount; i++ {
		tid := nextInt()
		tx := nextInt()
		ty := nextInt()
		raw := strings.TrimSpace(nextToken())
		desired := []int{}
		if raw != "x" && raw != "" {
			parts := strings.Split(raw, ",")
			for _, p := range parts {
				p = strings.TrimSpace(p)
				if v, err := strconv.Atoi(p); err == nil {
					desired = append(desired, v)
				}
			}
		}
		towns = append(towns, Town{id: tid, x: tx, y: ty, desired: desired, rawDes: raw})
	}

	// Pre-calculate safe connections (towns in adjacent regions)
	safeConnectionPairs = findSafeConnections()
	if len(safeConnectionPairs) > 0 {
		fmt.Fprintf(os.Stderr, "Found %d safe connection(s) that can never be disrupted\n", len(safeConnectionPairs))
	}

	// Game loop
	for {
		tok := nextToken()
		if tok == "" {
			return
		}
		myScore, _ := strconv.Atoi(tok)
		_ = myScore
		foeScore := nextInt()
		_ = foeScore

		// Read ALL cell states
		for i := 0; i < cellsCount; i++ {
			cells[i].trackOwner = nextInt()
			cells[i].instability = nextInt()
			cells[i].inked = nextInt()
			cells[i].partStr = strings.TrimSpace(nextToken())
			// Update our tracks map
			if cells[i].trackOwner == myId {
				ourTracks[i] = true
			}
		}

		// Analyze existing connections from partOfActiveConnections
		fmt.Fprintf(os.Stderr, "\n=== EXISTING CONNECTIONS ===\n")

		// Collect all unique town pairs from partOfActiveConnections
		townPairs := make(map[string]bool)
		for i := 0; i < cellsCount; i++ {
			if cells[i].partStr == "x" || cells[i].partStr == "" {
				continue
			}
			// Parse town pairs like "1-2,1-3,4-7"
			pairs := strings.Split(cells[i].partStr, ",")
			for _, pair := range pairs {
				pair = strings.TrimSpace(pair)
				if pair != "" {
					townPairs[pair] = true
				}
			}
		}

		// Analyze each town pair connection
		for pairStr := range townPairs {
			parts := strings.Split(pairStr, "-")
			if len(parts) != 2 {
				continue
			}
			townId1, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
			townId2, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
			if err1 != nil || err2 != nil {
				continue
			}

			// Find the towns
			var town1, town2 Town
			found1, found2 := false, false
			for _, t := range towns {
				if t.id == townId1 {
					town1 = t
					found1 = true
				}
				if t.id == townId2 {
					town2 = t
					found2 = true
				}
			}
			if !found1 || !found2 {
				continue
			}

			// Get the actual path between these towns
			cost, path := astar(town1.x, town1.y, town2.x, town2.y)
			if path == nil || cost >= 1<<27 {
				continue
			}

			// Count track ownership along the path
			ourTrackCount := 0
			enemyTrackCount := 0
			neutralTrackCount := 0

			for _, p := range path {
				// Skip town cells
				isTownCell := false
				for _, t := range towns {
					if t.x == (p%width) && t.y == (p/width) {
						isTownCell = true
						break
					}
				}
				if isTownCell {
					continue
				}

				if cells[p].trackOwner == myId {
					ourTrackCount++
				} else if cells[p].trackOwner == 1-myId {
					enemyTrackCount++
				} else if cells[p].trackOwner == 2 {
					neutralTrackCount++
				}
			}

			fmt.Fprintf(os.Stderr, "Existing Connection: Town%d to Town%d - Our Tracks: %d, Enemy Tracks: %d, Neutral: %d\n",
				townId1, townId2, ourTrackCount, enemyTrackCount, neutralTrackCount)
		}

		// Now process: evaluate all connections
		allScores := evaluateAllConnections()

		// Merge safe connections at the front (highest priority)
		for _, safeConn := range safeConnectionPairs {
			connKey := fmt.Sprintf("%d-%d", safeConn.srcTown, safeConn.dstTown)

			// Check if this safe connection is already complete
			srcTown := towns[0]
			dstTown := towns[0]
			for _, t := range towns {
				if t.id == safeConn.srcTown {
					srcTown = t
				}
				if t.id == safeConn.dstTown {
					dstTown = t
				}
			}

			if connectionExists(srcTown.x, srcTown.y, dstTown.x, dstTown.y) {
				safeConnectionsBuilt[connKey] = true
				continue
			}

			// Recalculate path in case conditions changed
			cost, path := astar(srcTown.x, srcTown.y, dstTown.x, dstTown.y)
			if path != nil && cost < 1<<27 {
				cs := scoreConnection(srcTown, dstTown, path, cost)
				if cs.cost > 0 {
					cs.score += 1000.0 // Keep the safe connection bonus
					allScores = append([]ConnectionScore{cs}, allScores...)
				}
			}
		}

		// Debug output: show all scores
		// if len(allScores) > 0 {
		// 	fmt.Fprintf(os.Stderr, "All Connection Scores:\n")
		// 	for _, s := range allScores {
		// 		fmt.Fprintf(os.Stderr, "  Score: %.1f - Town%d to Town%d (cost=%d, gain=%d, enemyGain=%d)\n",
		// 			s.score, s.srcTown, s.dstTown, s.cost, s.gain, s.enemyGain)
		// 	}
		// } else {
		// 	fmt.Fprintf(os.Stderr, "No valid connections found\n")
		// }

		var actions []string
		paintUsed := 0

		// PRIORITY 1: Check if any of our connections need repair due to unstable regions
		repairs := findConnectionsNeedingRepair()
		if len(repairs) > 0 {
			// Focus on repairing the most urgent connection
			urgentRepair := repairs[0]
			fmt.Fprintf(os.Stderr, "URGENT REPAIR: Town%d to Town%d through unstable region!\n",
				urgentRepair.srcTown, urgentRepair.dstTown)

			// Find destination town
			var dstTown Town
			for _, t := range towns {
				if t.id == urgentRepair.dstTown {
					dstTown = t
				}
			}

			// Paint the repair path from the repair point
			repairX := urgentRepair.repairFrom % width
			repairY := urgentRepair.repairFrom / width
			paintActions := paintFromBothEnds(urgentRepair.newPath, repairX, repairY, dstTown.x, dstTown.y, PAINT_PER_TURN-paintUsed)
			actions = append(actions, paintActions...)

			// Calculate paint used
			for _, a := range paintActions {
				if strings.HasPrefix(a, "PLACE_TRACKS") {
					parts := strings.Split(a, " ")
					if len(parts) >= 3 {
						x, _ := strconv.Atoi(parts[1])
						y, _ := strconv.Atoi(parts[2])
						cellIdx := idx(x, y)
						paintUsed += costAt(cellIdx)
						ourTracks[cellIdx] = true
					}
				}
			}
		}

		// PRIORITY 2: Use remaining paint on best connections
		// Continue painting on connections until we run out of paint
		for connIdx := 0; connIdx < len(allScores) && paintUsed < PAINT_PER_TURN; connIdx++ {
			best := allScores[connIdx]

			// Find source and destination towns
			var srcTown, dstTown Town
			for _, t := range towns {
				if t.id == best.srcTown {
					srcTown = t
				}
				if t.id == best.dstTown {
					dstTown = t
				}
			}

			// Paint from both ends with remaining budget
			remainingBudget := PAINT_PER_TURN - paintUsed
			if remainingBudget <= 0 {
				break
			}

			paintActions := paintFromBothEnds(best.path, srcTown.x, srcTown.y, dstTown.x, dstTown.y, remainingBudget)
			if len(paintActions) == 0 {
				continue // This connection has nothing to paint, try next one
			}

			actions = append(actions, paintActions...)

			// Calculate paint used and update ourTracks
			for _, a := range paintActions {
				if strings.HasPrefix(a, "PLACE_TRACKS") {
					parts := strings.Split(a, " ")
					if len(parts) >= 3 {
						x, _ := strconv.Atoi(parts[1])
						y, _ := strconv.Atoi(parts[2])
						cellIdx := idx(x, y)
						paintUsed += costAt(cellIdx)
						ourTracks[cellIdx] = true
					}
				}
			}

			if connIdx == 0 {
				fmt.Fprintf(os.Stderr, "Primary connection: Town%d to Town%d (painted with %d points)\n",
					best.srcTown, best.dstTown, paintUsed)
			}
		}

		// Always try to disrupt
		regionToDisrupt := pickRegionToDisrupt()
		if regionToDisrupt != -1 {
			actions = append(actions, fmt.Sprintf("DISRUPT %d", regionToDisrupt))
		}

		// Output actions (always output at least WAIT)
		if len(actions) > 0 {
			// Add debug output to show the selected connection before outputting the score
			fmt.Fprintf(os.Stderr, "Selected connection for output: %s\n", strings.Join(actions, ";"))

			// Add debug output to indicate the chosen connection before the score
			if len(allScores) > 0 {
				best := allScores[0]
				fmt.Fprintf(os.Stderr, "We chose to connect Town%d to Town%d\n", best.srcTown, best.dstTown)
			}

			fmt.Println(strings.Join(actions, ";"))
		} else {
			fmt.Println("WAIT")
		}
	}
}
