#!/usr/bin/python3
from sys import stdin
from itertools import combinations

from search import (
	Problem,
	Node,
	astar_search,
	breadth_first_tree_search,
	depth_first_graph_search,
	depth_first_tree_search,
	greedy_search,
	recursive_best_first_search,
)

class SlitherlinkState:
	__slots__ = ("board", "id")
	state_id = 0

	def __init__(self, board):
		self.board = board
		self.id = SlitherlinkState.state_id
		SlitherlinkState.state_id += 1

	def __lt__(self, other):
		return self.id < other.id

	def __eq__(self, other):
		"""Funçãp de igualdade para ajudar a evitar estados repetidos /
		duplicados nos algoritmos de pesquisa.
		
		Dois estados são iguais se as suas arestas ativas e bloqueadas forem
		iguais."""
		if not isinstance(other, SlitherlinkState): return False
		return self.board.active_edges == other.board.active_edges \
			and self.board.blocked_edges == other.board.blocked_edges

	def __hash__(self):
		"""Função de hash para ajudar a evitar estados repetidos /
		duplicados nos algoritmos de pesquisa, da mesma forma que a função de
		igualdade."""
		return hash((frozenset(self.board.active_edges),
					 frozenset(self.board.blocked_edges)))

class Board:
	"""Representação interna de um tabuleiro de Slitherlink."""
	# slots: reduz o custo de copiar tantas vezes necessarias o tabuleiro.
	__slots__ = ("grid", "rows", "columns", "active_edges", "blocked_edges")

	def __init__(self, grid, rows, columns):
		self.grid = grid
		self.rows = rows
		self.columns = columns
		self.active_edges = set()
		self.blocked_edges = set()

	def get_cell_edges(self, row:int, column:int) -> list:
		"""Devolve os arestas da célula enviada no argumento."""
		return [
			("h", row, column),       # cima
			("h", row + 1, column),   # baixo
			("v", row, column),       # esquerda
			("v", row, column + 1),   # direita
		]

	def get_active_edges(self, row:int, column:int) -> int:
		"""Devolve o número de arestas ativas"""
		return sum(e in self.active_edges
				   for e in self.get_cell_edges(row, column))

	def cell_code(self, row:int, column:int) -> str:
		"""Devolve o código cima, direita, baixo, esquerda da célula."""
		edges = [
			("h", row, column),
			("v", row, column + 1),
			("h", row + 1, column),
			("v", row, column),
		]
		return "".join("1" if e in self.active_edges else "0" for e in edges)

	def print(self) -> str:
		"""Devolve uma string representando o tabuleiro no formato indicado."""
		lines = []
		for r in range(self.rows):
			row_codes = [self.cell_code(r, c) for c in range(self.columns)]
			lines.append("\t".join(row_codes))
		return "\n".join(lines)

	def copy(self):
		"""Devolve uma cópia do tabuleiro, incluindo as arestas ativas."""
		new = Board(self.grid, self.rows, self.columns)
		new.active_edges = self.active_edges.copy()
		new.blocked_edges = self.blocked_edges.copy()
		return new

	@staticmethod
	def parse_instance():
		"""Lê o test do standard input (stdin) que é passado como argumento
		e retorna uma instância da classe Board.

		Por exemplo:
			$ python3 pipe.py < test-01.txt

			> from sys import stdin
			> line = stdin.readline().split()
		"""
		grid = []
		columns = None
		for line in stdin:
			line = line.strip()
			if not line: continue
			cells = line.split()
			if columns is None: columns = len(cells)
			# linhas extra com tamanho diferente não pertencem à instância
			elif len(cells) != columns: break

			row = []
			for cell in cells:
				if cell == ".": row.append(None)
				else: row.append(int(cell))
			grid.append(row)

		rows = len(grid)
		columns = columns if columns is not None else 0
		return Board(grid, rows, columns)

class Slitherlink(Problem):
	def __init__(self, board: Board, gui=None):
		"""O construtor especifica o estado inicial"""
		initial_state = SlitherlinkState(board)
		super().__init__(initial_state)
		self.rows = board.rows
		self.columns = board.columns
		self.gui = gui

		# arestas horizontais e verticais do tabuleiro
		self._all_edges = set()
		for r in range(board.rows + 1):
			for c in range(board.columns):
				self._all_edges.add(("h", r, c))
		for r in range(board.rows):
			for c in range(board.columns + 1):
				self._all_edges.add(("v", r, c))

		# caches do tabuleiro para evitar recalcular em cada estado
		self._edge_vertices = {}
		for edge in self._all_edges:
			kind, r, c = edge
			if kind == "h":
				self._edge_vertices[edge] = ((r, c), (r, c + 1))
			else:
				self._edge_vertices[edge] = ((r, c), (r + 1, c))

		self._cell_edges = {
			(r, c): board.get_cell_edges(r, c)
			for r in range(board.rows)
			for c in range(board.columns)
		}

		self._numbered_cells = [
			(r, c, board.grid[r][c])
			for r in range(board.rows)
			for c in range(board.columns)
			if board.grid[r][c] is not None
		]

		self.vertex_edges = {}
		self._vertices = self.get_all_vertices()
		for vertex in self._vertices:
			self.vertex_edges[vertex] = [
				e for e in self._all_edges
				if vertex in self._edge_vertices[e]
			]

	def get_all_vertices(self):
		"""Retorna todos os vértices do tabuleiro."""
		vertices = set()
		for edge in self._all_edges:
			u, v = self._edge_vertices[edge]
			vertices.add(u)
			vertices.add(v)
		return vertices

	def would_break_clue(self, board, edge):
		"""Verifica se alguma das células adjacentes tem mais arestas ativas
		do que o seu número."""
		kind, r, c = edge
		cells = []

		if kind == "h":
			if r > 0: cells.append((r-1, c))
			if r < board.rows: cells.append((r, c))
		else:
			if c > 0: cells.append((r, c-1))
			if c < board.columns: cells.append((r, c))

		for (cr, cc) in cells:
			clue = board.grid[cr][cc]
			if clue is not None \
				and board.get_active_edges(cr, cc) + 1 > clue: return True
		return False

	def vertex_degrees(self, edges):
		"""Devolve o grau de cada vértice do tabuleiro."""
		deg = {}
		for e in edges:
			u, v = self._edge_vertices[e]
			deg[u] = deg.get(u, 0) + 1
			deg[v] = deg.get(v, 0) + 1
		return deg

	def vertex_degree(self, active_edges, vertex):
		"""Devolve o grau de um único vértice."""
		return sum(e in active_edges for e in self.vertex_edges[vertex])

	def vertex_has_dead_end(self, board, active_edges, vertex):
		"""Verifica se um vértice específico ficou com grau 1 sem saída."""
		if self.vertex_degree(active_edges, vertex) != 1: return False
		return not any(
			e not in active_edges and e not in board.blocked_edges
			for e in self.vertex_edges[vertex]
		)
	
	def adjacent_cells_of_edge(self, edge):
		"""Devolve as células adjacentes a uma aresta."""
		kind, r, c = edge
		cells = []
		if kind == "h":
			if r > 0: cells.append((r-1, c))
			if r < self.rows: cells.append((r, c))
		else:
			if c > 0: cells.append((r, c-1))
			if c < self.columns: cells.append((r, c))
		return cells

	def affected_cells(self, edges):
		"""Devolve as células tocadas por um conjunto de arestas."""
		cells = set()
		for edge in edges: cells.update(self.adjacent_cells_of_edge(edge))
		return cells

	def affected_vertices(self, edges):
		"""Devolve os vértices tocados por um conjunto de arestas."""
		vertices = set()
		for edge in edges: vertices.update(self._edge_vertices[edge])
		return vertices

	def get_adjacent_cells(self, active_edges):
		"""Devolve um dicionário com todos os vértices adjacentes a cada
		vértice, considerando apenas as arestas ativas."""
		adj = {}
		for e in active_edges:
			u, v = self._edge_vertices[e]
			if u not in adj: adj[u] = []
			if v not in adj: adj[v] = []
			adj[u].append(v)
			adj[v].append(u)
		return adj

	def has_cycle(self, active_edges):
		"""Verifica se as arestas ativas formam um ciclo único em qualquer
		local do tabuleiro."""
		adj = self.get_adjacent_cells(active_edges)
		if not adj: return False

		visited = set()

		def dfs(u, parent):
			"""Verifica se existe um ciclo alcançável a partir de u"""
			visited.add(u)
			for v in adj[u]:
				if v == parent: continue
				if v in visited or dfs(v, u): return True
			return False

		for u in adj:
			if u not in visited and dfs(u, None): return True
		return False

	def is_fully_connected(self, active_edges):
		"""Verifica se as arestas ativas formam um único componente conexo."""
		adj = self.get_adjacent_cells(active_edges)
		if not adj: return False

		visited = set()

		def dfs(u):
			"""Marca todos os vértices alcançáveis a partir de u."""
			visited.add(u)
			for v in adj[u]:
				if v not in visited: dfs(v)

		dfs(next(iter(adj)))
		return len(visited) == len(adj)

	def is_valid_edge(self, board, edge):
		"""Verifica se uma aresta pode ser ativada no estado atual."""
		if edge in board.active_edges or edge in board.blocked_edges:
			return False

		# só os dois vértices da aresta podem mudar de grau
		temp = board.active_edges | {edge}
		for vertex in self._edge_vertices[edge]:
			if self.vertex_degree(temp, vertex) > 2 \
			or self.vertex_has_dead_end(board, temp, vertex): return False
		return not self.would_break_clue(board, edge)

	def forced_action(self, board):
		"""Devolve uma ação forçada (arestas a ativar / bloquear), se
		existir."""
		new_board = board.copy()

		while True:
			active, blocked = set(), set()
			active_edges = new_board.active_edges
			blocked_edges = new_board.blocked_edges

			# ações baseadas em células
			for r, c, clue in self._numbered_cells:
				edges = self._cell_edges[(r, c)]
				active_count = sum(e in active_edges for e in edges)
				unknown = [e for e in edges
					if e not in active_edges and e not in blocked_edges]
				missing = clue - active_count

				if missing < 0 or missing > len(unknown): return False
				if missing == len(unknown): active.update(unknown)
				if missing == 0: blocked.update(unknown)

				# se a pista for 3, ter duas arestas ativas ainda
				# não significa que as outras devem ser bloqueadas
				if clue == 2 and active_count == 2:
					top, bottom, left, right = edges
					if top in active_edges and bottom in active_edges:
						blocked.update([left, right])
					if left in active_edges and right in active_edges:
						blocked.update([top, bottom])

					adjacent_rules = [
						(top, left, bottom),
						(top, right, bottom),
						(bottom, left, top),
						(bottom, right, top),
					]

					for e1, e2, opposite in adjacent_rules:
						if e1 in active_edges and e2 in active_edges:
							blocked.add(opposite)

			# ações baseadas em vértices
			deg = self.vertex_degrees(active_edges)
			for vertex in self._vertices:
				d = deg.get(vertex, 0)
				unknown = [e for e in self.vertex_edges[vertex]
						if e not in active_edges and e not in blocked_edges]

				if d > 2: return False
				elif d == 2: blocked.update(unknown)
				elif d == 0:
					if len(unknown) == 1: blocked.add(unknown[0])
				else:
					if d == 1 and len(unknown) == 1: active.add(unknown[0])

			active -= active_edges
			blocked -= blocked_edges
			blocked -= active
			if not active and not blocked: break

			new_board.active_edges |= active
			new_board.blocked_edges |= blocked
			if new_board.active_edges & new_board.blocked_edges: return False

		if (new_board.active_edges == board.active_edges and
			new_board.blocked_edges == board.blocked_edges):
			return None

		return (
			tuple(sorted(new_board.active_edges - board.active_edges)),
			tuple(sorted(new_board.blocked_edges - board.blocked_edges))
		)

	def propagate(self, board):
		"""Aplica todas as ações forçadas possíveis a partir do estado
		atual"""
		new_board = board.copy()

		while True:
			forced = self.forced_action(new_board)
			if forced is False: return None
			elif forced is None: break

			active_edges, blocked_edges = forced
			new_board.active_edges |= set(active_edges)
			new_board.blocked_edges |= set(blocked_edges)

			if new_board.active_edges & new_board.blocked_edges: return None
		return new_board

	def is_complete_cycle(self, board):
		"""Verifica se o ciclo existente já é uma solução completa."""
		for r, c, clue in self._numbered_cells:
			edges = self._cell_edges[(r, c)]
			if sum(e in board.active_edges for e in edges) != clue:
				return False

		deg = self.vertex_degrees(board.active_edges)
		return deg and not any(d != 2 for d in deg.values()) \
			and self.is_fully_connected(board.active_edges)

	def is_action_consistent(self, board, changed_edges):
		"""Verifica apenas células e vértices afetados pela ação."""
		active_edges, blocked_edges = board.active_edges, board.blocked_edges
		if active_edges & blocked_edges: return False

		for r, c in self.affected_cells(changed_edges):
			clue = board.grid[r][c]
			if clue is None: continue

			edges = board.get_cell_edges(r, c)
			active = sum(e in active_edges for e in edges)
			unknown = sum(e not in active_edges
						  and e not in blocked_edges for e in edges)
			if active > clue or active + unknown < clue: return False
			if unknown == 0 and active != clue: return False

		for vertex in self.affected_vertices(changed_edges):
			if self.vertex_degree(active_edges, vertex) > 2:
				return False
			if self.vertex_has_dead_end(board, active_edges, vertex):
				return False

		# ciclo fechado antes de satisfazer todas as pistas não pode crescer
		if active_edges and self.has_cycle(active_edges) \
			and not self.is_complete_cycle(board):
			return False

		return True
	
	def is_valid_action(self, board, action):
		"""Verifica se um conjunto de arestas pode ser ativado em sequência."""
		active_edges, blocked_edges = action
		temp = board.copy()
		changed_edges = set(active_edges) | set(blocked_edges)
		for edge in active_edges:
			if not self.is_valid_edge(temp, edge): return False
			temp.active_edges.add(edge)
		for edge in blocked_edges:
			if edge in temp.active_edges: return False
			temp.blocked_edges.add(edge)

		return self.is_action_consistent(temp, changed_edges)

	def actions(self, state: SlitherlinkState):
		"""Retorna uma lista de ações que podem ser executadas a
		partir do estado passado como argumento."""
		board = state.board

		forced = self.forced_action(board)
		if forced is False: return []
		if forced is not None:
			return [forced] if self.is_valid_action(board, forced) else []

		best_actions = None
		best_score = None

		# escolher a célula numerada mais restrita ao invés de gerar ações
		# para todas as arestas do tabuleiro
		for r, c, clue in self._numbered_cells:
			edges = self._cell_edges[(r, c)]
			active = sum(e in board.active_edges for e in edges)
			blocked = sum(e in board.blocked_edges for e in edges)
			unknown = [
				e for e in edges
				if e not in board.active_edges
				and e not in board.blocked_edges
			]
			missing = clue - active

			if missing < 0: return []
			if active + len(unknown) < clue: return []
			if missing == 0: continue

			valid_active = [e for e in unknown if self.is_valid_edge(board, e)]
			if len(valid_active) < missing: return []

			actions = []
			# escolher as células ativas e bloquear o resto
			for active_choice in combinations(valid_active, missing):
				active_set = set(active_choice)
				blocked_choice = tuple(e for e in unknown
									   if e not in active_set)
				action = (tuple(active_choice), blocked_choice)
				if self.is_valid_action(board, action):
					actions.append(action)

			if not actions: return []

			# Priorizar células com menos opções e mais preenchidas
			score = (len(actions), len(unknown), -active, blocked)
			if best_score is None or score < best_score:
				best_score = score
				best_actions = actions

		if best_actions is not None: return best_actions

		unknown_edges = self._all_edges - board.active_edges \
										- board.blocked_edges
		if not unknown_edges: return []

		# caso já não haja células numeradas úteis,
		# escolher uma única aresta próxima das pistas.
		def edge_score(edge):
			cells = self.adjacent_cells_of_edge(edge)
			clues = [board.grid[r][c] for r, c in cells
					 if board.grid[r][c] is not None]
			return (0 if clues else 1, len(cells), -max(clues or [0]))

		edge = min(unknown_edges, key=edge_score)
		actions = []
		for action in [((), (edge,)), ((edge,), ())]:
			if self.is_valid_action(board, action): actions.append(action)
		return actions

	def result(self, state: SlitherlinkState, action):
		"""Retorna o estado resultante de executar a 'action' sobre
		'state' passado como argumento. A ação a executar deve ser uma
		das presentes na lista obtida pela execução de
		self.actions(state)."""
		new_board = state.board.copy()

		active_edges, blocked_edges = action
		for edge in active_edges: new_board.active_edges.add(edge)
		for edge in blocked_edges: new_board.blocked_edges.add(edge)

		propagated = self.propagate(new_board)
		if propagated is None: return SlitherlinkState(new_board)
		return SlitherlinkState(propagated)

	def goal_test(self, state: SlitherlinkState):
		"""Retorna True se e só se o estado passado como argumento é
		um estado objetivo. Deve verificar se todas as posições do tabuleiro
		estão preenchidas de acordo com as regras do problema."""
		board = state.board

		if not board.active_edges: return False
		for r, c, clue in self._numbered_cells:
			edges = self._cell_edges[(r, c)]
			if sum(e in board.active_edges for e in edges) != clue:
				return False

		# grau de cada vertex = 2
		deg = self.vertex_degrees(board.active_edges)
		if any(d != 2 for d in deg.values()): return False

		# garante ciclo único, não dois separados
		return self.has_cycle(board.active_edges) \
			and self.is_fully_connected(board.active_edges)
	
	def h(self, node: Node):
		"""Função heurística para a procura A*.
		
		Utiliza a distância, em arestas, até ao estado objetivo."""
		board, h = node.state.board, 0

		# arestas a mais / menos
		for r, c, clue in self._numbered_cells:
			edges = self._cell_edges[(r, c)]
			active = sum(e in board.active_edges for e in edges)
			if active != clue: h += abs(clue - active)
		return h

def slitherlink_dfs(problem):
	"""DFS iterativa
	
	Os estados só acrescentam arestas ativas/bloqueadas, por isso não voltam
	ao estado anterior.
	"""
	frontier = [problem.initial] # não guarda estados visitados

	while frontier:
		state = frontier.pop()

		if problem.goal_test(state): return state

		for action in problem.actions(state):
			frontier.append(problem.result(state, action))

	return None

if __name__ == "__main__":
	# Ler o ficheiro do standard input,
	board = Board.parse_instance()
	# Usar uma técnica de procura para resolver a instância,
  # you can change the search method here, see 'search.py'
	result = slitherlink_dfs(Slitherlink(board))
	# Retirar a solução a partir do nó resultante,
	if isinstance(result, Node):
		result = result.state # para algsoritmos de search.py
	final_board = result.board # type: ignore
	# Imprimir para o standard output.
	print(final_board.print())
