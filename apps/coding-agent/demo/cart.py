def total(prices, discount=0):
    """Add up prices and take off a percentage discount."""
    subtotal = sum(prices)
    return round(subtotal - discount, 2)
