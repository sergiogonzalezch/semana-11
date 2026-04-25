import json

ORDERS_DB = {
    "ORD-001": {"customer": "María García", "items": ["Latte de mazapán", "Chocolate oaxaqueño"],
                "total": 137.00, "status": "preparando", "branch": "Roma Norte"},
    "ORD-002": {"customer": "Carlos López", "items": ["Café de olla", "Cold brew 12 horas", "Limonada de albahaca"],
                "total": 165.00, "status": "entregado", "branch": "Coyoacán"},
    "ORD-003": {"customer": "Ana Martínez", "items": ["Matcha ceremonial", "Horchata con espresso"],
                "total": 146.00, "status": "en camino", "branch": "Condesa"},
    "ORD-004": {"customer": "Roberto Sánchez", "items": ["Latte de mazapán", "Latte de mazapán", "Café de olla"],
                "total": 199.00, "status": "preparando", "branch": "Roma Norte"},
}


def get_order(order_id: str) -> str:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return json.dumps({"error": f"Pedido '{order_id}' no encontrado"}, ensure_ascii=False)
    return json.dumps({"order_id": order_id.upper(), **order}, ensure_ascii=False)


def list_orders(branch: str = None, status: str = None) -> str:
    results = []
    for order_id, order in ORDERS_DB.items():
        if branch and branch.lower() not in order["branch"].lower():
            continue
        if status and status.lower() != order["status"].lower():
            continue
        results.append({"order_id": order_id, **order})
    if not results:
        return json.dumps({"message": "No se encontraron pedidos"}, ensure_ascii=False)
    return json.dumps(results, ensure_ascii=False)


GET_ORDER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_order",
        "description": "Consulta el estado de un pedido específico por su ID.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "ID: ORD-XXX"}},
            "required": ["order_id"]
        }
    }
}

LIST_ORDERS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_orders",
        "description": "Lista pedidos de Café Aurora. Filtra por sucursal o estado.",
        "parameters": {
            "type": "object",
            "properties": {
                "branch": {"type": "string", "description": "Roma Norte, Coyoacán, Condesa"},
                "status": {"type": "string", "enum": ["preparando", "en camino", "entregado"]}
            },
            "required": []
        }
    }
}